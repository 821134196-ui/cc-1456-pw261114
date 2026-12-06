"""主库 / 只读副本 / 可控回放。

关键区分：
* ``received_max_lsn`` —— 副本**已投递**日志中的最大编号，乱序投递时它可能很大；
* ``applied_lsn``      —— 从 1 开始**连续无缺口**应用到的编号，也就是真正的可见前沿。

代理只能依据 ``applied_lsn``（以及按键的版本）判断可见性，绝不能依据
``received_max_lsn``，否则会把历史查询转发给一个“收到了后续索引页、
却还没补齐前置提交”的陈旧副本。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class WalRecord:
    """主库产生的一条 WAL 记录，编号在主库侧严格连续、无缺口。"""

    lsn: int
    writes: dict[str, object]  # key -> 该提交写入的值


@dataclass(frozen=True)
class ReplicaReport:
    """副本向代理回报的状态快照。"""

    name: str
    applied_lsn: int          # 连续可见前沿
    received_max_lsn: int     # 已投递（含未应用）日志的最大编号

    @property
    def has_gap(self) -> bool:
        """已收到后续日志但前置提交尚未补齐。"""
        return self.received_max_lsn > self.applied_lsn


@dataclass
class _Waiter:
    """等待队列中的一个读请求（内部类型）。"""

    request_id: str
    keys: frozenset[str]
    read_lsn: int
    enqueue_tick: int
    deadline_tick: int


class Primary:
    """可写主库：产生无缺口 WAL，自身数据始终最新。"""

    def __init__(self) -> None:
        self._next_lsn = 1
        self.wal: list[WalRecord] = []
        self.data: dict[str, object] = {}

    @property
    def applied_lsn(self) -> int:
        return self._next_lsn - 1

    def write(self, writes: dict[str, object]) -> WalRecord:
        record = WalRecord(lsn=self._next_lsn, writes=dict(writes))
        self._next_lsn += 1
        self.wal.append(record)
        self.data.update(record.writes)
        return record

    def record(self, lsn: int) -> WalRecord:
        return self.wal[lsn - 1]

    def read(self, keys: frozenset[str]) -> dict[str, object]:
        return {k: self.data[k] for k in keys}


class Replica:
    """只读副本：日志投递与回放顺序完全由外部手工控制。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self.data: dict[str, object] = {}
        # 每个键当前已应用版本的 LSN（用于按数据项计算可见前沿）
        self.key_versions: dict[str, int] = {}
        self._delivered: dict[int, WalRecord] = {}
        self._applied: set[int] = set()
        self._applied_lsn = 0
        self._waiters: list[_Waiter] = []

    # ------------------------------------------------------------------ 状态
    @property
    def applied_lsn(self) -> int:
        return self._applied_lsn

    @property
    def received_max_lsn(self) -> int:
        return max(self._delivered, default=0)

    def report(self) -> ReplicaReport:
        return ReplicaReport(
            name=self.name,
            applied_lsn=self._applied_lsn,
            received_max_lsn=self.received_max_lsn,
        )

    # ------------------------------------------------------------ 投递/回放
    def deliver(self, records: list[WalRecord] | WalRecord) -> None:
        """把日志记录投递给副本，但**不**应用 —— 回放顺序由 apply_* 控制。"""
        if isinstance(records, WalRecord):
            records = [records]
        for rec in records:
            self._delivered[rec.lsn] = rec

    def apply_next(self) -> Optional[WalRecord]:
        """应用连续序列中的下一条；前置缺失（有缺口）时返回 None。

        这正是“手工控制回放”的单步入口：即使 LSN 更大的索引页已经投递，
        只要 LSN 更小的提交没到，这里就无法推进可见前沿。
        """
        nxt = self._applied_lsn + 1
        rec = self._delivered.get(nxt)
        if rec is None:
            return None
        self._applied.add(nxt)
        self._applied_lsn = nxt
        for key, value in rec.writes.items():
            self.data[key] = value
            self.key_versions[key] = nxt
        return rec

    def apply_available(self) -> int:
        """应用所有当前可以连续应用的记录，返回应用条数。"""
        count = 0
        while self.apply_next() is not None:
            count += 1
        return count

    def play(self, lsn_order: list[int]) -> int:
        """按给定 LSN 顺序手工回放；缺前置的记录被跳过，返回成功应用条数。

        乱序场景下调用方可先投递全部记录，再用本方法刻意“先放后一批、
        压着前一批”，验证可见前沿不会被 received_max_lsn 推着走。
        """
        count = 0
        for lsn in lsn_order:
            if lsn == self._applied_lsn + 1 and lsn in self._delivered:
                self.apply_next()
                count += 1
        return count

    # ------------------------------------------------------------ 可见前沿
    def frontier_for(self, keys: frozenset[str]) -> Optional[int]:
        """该副本对给定读集合能保证可见的最大 LSN。

        * 任一所需数据项尚未出现 -> None（根本不能服务该读）；
        * 空读集合 -> 全库连续应用点；
        * 否则取所需各数据项版本的最小值（瓶颈项决定前沿）。
        """
        if not keys:
            return self._applied_lsn
        if any(k not in self.key_versions for k in keys):
            return None
        return min(self.key_versions[k] for k in keys)

    def can_serve(self, keys: frozenset[str], read_lsn: int) -> bool:
        """读己之写判据：前沿必须覆盖请求声明的读版本。"""
        frontier = self.frontier_for(keys)
        return frontier is not None and frontier >= read_lsn

    def read(self, keys: frozenset[str]) -> dict[str, object]:
        return {k: self.data[k] for k in keys}

    # -------------------------------------------------------------- 等待队列
    def enqueue_waiter(self, waiter: "_Waiter") -> None:
        self._waiters.append(waiter)

    def snapshot_waiters(self) -> tuple["_Waiter", ...]:
        return tuple(self._waiters)

    def remove_waiter(self, request_id: str) -> Optional["_Waiter"]:
        for i, w in enumerate(self._waiters):
            if w.request_id == request_id:
                return self._waiters.pop(i)
        return None

    @property
    def waiter_count(self) -> int:
        return len(self._waiters)
