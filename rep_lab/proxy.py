"""读代理：依据**可见前沿**（而非最新回报编号）路由读请求。

每个读请求自带声明：
    读版本 read_lsn + 所需数据项 keys + 不可满足时的策略 ReadPolicy。

三种策略：
* ``FAIL_PRIMARY``        —— 副本不可见就**明确失败**，绝不碰主库（低延迟首选）；
* ``GO_PRIMARY``          —— 副本不可见就**转主**；
* ``WAIT_FAIL_PRIMARY``   —— 先在副本**等待队列**里挂起，超时再明确失败
                             （优先节省主库容量）。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional

from .replication import Primary, Replica, _Waiter


class ReadPolicy(enum.Enum):
    FAIL_PRIMARY = "fail"
    GO_PRIMARY = "go_primary"
    WAIT_FAIL_PRIMARY = "wait_then_fail"


class RoutingMode(enum.Enum):
    """驱动侧的路由偏好，决定请求被盖上哪种默认策略与等待预算。"""

    LOW_LATENCY = "low_latency"                       # 失败即返回，主库零占用
    SAVE_PRIMARY_CAPACITY = "save_primary_capacity"   # 先等副本，尽量不转主


class DecisionStatus(enum.Enum):
    SERVED_REPLICA = "served_replica"
    SERVED_PRIMARY = "served_primary"
    WAITING = "waiting"
    FAILED = "failed"


@dataclass(frozen=True)
class ReadRequest:
    request_id: str
    keys: frozenset[str]
    read_lsn: int
    policy: ReadPolicy


@dataclass(frozen=True)
class Decision:
    request_id: str
    status: DecisionStatus
    target: Optional[str]          # 副本名 / "primary" / None
    tick: int
    waited_ticks: int = 0


@dataclass
class ProxyStats:
    served_replica: int = 0
    served_primary: int = 0          # 转主次数
    failed: int = 0                  # 明确失败（含等待超时）
    waits_started: int = 0           # 进入等待队列的请求数
    wait_satisfied: int = 0          # 等待后由副本满足
    wait_then_fail: int = 0          # 等待超时后失败
    wait_ticks_total: int = 0
    peak_queue: int = 0
    replica_served: dict[str, int] = field(default_factory=dict)
    replica_peak_queue: dict[str, int] = field(default_factory=dict)

    @property
    def primary_redirects(self) -> int:
        return self.served_primary


class Proxy:
    def __init__(
        self,
        primary: Primary,
        replicas: dict[str, Replica],
        wait_budget_ticks: int = 3,
    ) -> None:
        self.primary = primary
        self.replicas = dict(replicas)
        self.wait_budget_ticks = wait_budget_ticks
        self.stats = ProxyStats()
        self.decisions_log: list[Decision] = []
        # 代理层全局登记：每个等待者同时只挂在一个副本上，保证只裁决一次
        self._waiters: dict[str, _Waiter] = {}
        self._owner_of: dict[str, Replica] = {}

    # ------------------------------------------------------------ 选副本
    def _eligible(self, req: ReadRequest) -> list[Replica]:
        """可见前沿覆盖读版本的副本 —— 只看 applied_lsn/按键版本，不看回报最大编号。"""
        return [
            r for r in self.replicas.values()
            if r.can_serve(req.keys, req.read_lsn)
        ]

    @staticmethod
    def _pick_best(replicas: list[Replica], keys: frozenset[str]) -> Replica:
        """前沿最高者优先，平手按名字取确定性结果。"""
        def score(r: Replica) -> tuple[int, str]:
            f = r.frontier_for(keys)
            return (f if f is not None else -1, r.name)

        return max(replicas, key=score)

    def _best_candidate(self, keys: frozenset[str]) -> Replica:
        """当前没人能服务时，选择最有希望先追上的副本入队。

        排序：可见前沿 -> 在途日志最大编号（在途越多越可能先补齐）-> 名字。
        """
        def score(r: Replica) -> tuple[int, int, str]:
            f = r.frontier_for(keys)
            return (
                f if f is not None else -1,
                r.received_max_lsn,
                r.name,
            )

        return max(self.replicas.values(), key=score)

    # ------------------------------------------------------------ 入口
    def handle(self, req: ReadRequest, now_tick: int) -> Decision:
        eligible = self._eligible(req)
        if eligible:
            chosen = self._pick_best(eligible, req.keys)
            self.stats.served_replica += 1
            self.stats.replica_served[chosen.name] = (
                self.stats.replica_served.get(chosen.name, 0) + 1
            )
            d = Decision(req.request_id, DecisionStatus.SERVED_REPLICA,
                         chosen.name, now_tick)
            self.decisions_log.append(d)
            return d

        if req.policy is ReadPolicy.FAIL_PRIMARY:
            return self._fail(req, now_tick)
        if req.policy is ReadPolicy.GO_PRIMARY:
            return self._go_primary(req, now_tick)

        # WAIT_FAIL_PRIMARY：挂到最有希望的副本上
        target = self._best_candidate(req.keys)
        waiter = _Waiter(
            request_id=req.request_id,
            keys=req.keys,
            read_lsn=req.read_lsn,
            enqueue_tick=now_tick,
            deadline_tick=now_tick + self.wait_budget_ticks,
        )
        target.enqueue_waiter(waiter)
        self._waiters[req.request_id] = waiter
        self._owner_of[req.request_id] = target
        self.stats.waits_started += 1
        self._bump_queue_peaks()
        d = Decision(req.request_id, DecisionStatus.WAITING, target.name, now_tick)
        self.decisions_log.append(d)
        return d

    def _go_primary(self, req: ReadRequest, now_tick: int) -> Decision:
        self.stats.served_primary += 1
        d = Decision(req.request_id, DecisionStatus.SERVED_PRIMARY,
                     "primary", now_tick)
        self.decisions_log.append(d)
        return d

    def _fail(self, req: ReadRequest, now_tick: int,
              waited: int = 0) -> Decision:
        self.stats.failed += 1
        if waited:
            self.stats.wait_then_fail += 1
        d = Decision(req.request_id, DecisionStatus.FAILED, None,
                     now_tick, waited_ticks=waited)
        self.decisions_log.append(d)
        return d

    # ------------------------------------------------------- 每个 tick 推进
    def tick(self, now_tick: int) -> list[Decision]:
        """重评所有等待者：截止优先，其次前沿追上则服务。

        到预算时刻就明确失败 —— 即使副本同一 tick 刚好追上也不再服务，
        迟到的日志不能推翻已做出的失败裁决。等待者由代理层全局登记，
        每个请求保证只裁决一次；失败的等待时长按预算封顶统计。
        """
        resolved: list[Decision] = []
        for request_id, waiter in list(self._waiters.items()):
            replica = self._owner_of[request_id]
            if now_tick > waiter.deadline_tick:
                replica.remove_waiter(request_id)
                del self._waiters[request_id]
                waited = self.wait_budget_ticks
                self.stats.wait_ticks_total += waited
                d = self._fail(_as_request(waiter), now_tick, waited=waited)
            elif replica.can_serve(waiter.keys, waiter.read_lsn):
                replica.remove_waiter(request_id)
                del self._waiters[request_id]
                waited = now_tick - waiter.enqueue_tick
                self.stats.served_replica += 1
                self.stats.wait_satisfied += 1
                self.stats.wait_ticks_total += waited
                self.stats.replica_served[replica.name] = (
                    self.stats.replica_served.get(replica.name, 0) + 1
                )
                d = Decision(request_id, DecisionStatus.SERVED_REPLICA,
                             replica.name, now_tick, waited_ticks=waited)
            else:
                continue
            del self._owner_of[request_id]
            if d.status is not DecisionStatus.FAILED:
                # _fail() 内部已记日志；这里只补成功路径
                self.decisions_log.append(d)
            resolved.append(d)
        self._bump_queue_peaks()
        return resolved

    def _bump_queue_peaks(self) -> None:
        total = 0
        for name, r in self.replicas.items():
            total += r.waiter_count
            prev = self.stats.replica_peak_queue.get(name, 0)
            if r.waiter_count > prev:
                self.stats.replica_peak_queue[name] = r.waiter_count
        if total > self.stats.peak_queue:
            self.stats.peak_queue = total


def _as_request(waiter: _Waiter) -> ReadRequest:
    return ReadRequest(
        request_id=waiter.request_id,
        keys=waiter.keys,
        read_lsn=waiter.read_lsn,
        policy=ReadPolicy.WAIT_FAIL_PRIMARY,
    )


def snapshot_at(primary: Primary, keys: frozenset[str], lsn: int) -> dict[str, object]:
    """主库在指定 LSN 的历史快照 —— 读己之写的正确性基准。"""
    out: dict[str, object] = {}
    for rec in primary.wal[:lsn]:
        for k in keys:
            if k in rec.writes:
                out[k] = rec.writes[k]
    return out


def naive_max_lsn_choice(replicas: dict[str, Replica]) -> Replica:
    """错误示范：只看最新回报编号（received_max_lsn）选副本。

    乱序投递时这会选中一个“后一批索引页已到、前一批提交缺失”的陈旧副本，
    它的连续可见前沿 applied_lsn 其实很低。
    """
    return max(replicas.values(), key=lambda r: (r.received_max_lsn, r.name))
