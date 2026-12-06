"""确定性负载：同一条写入/投递/回放/请求时间线，可在两种路由偏好下复跑。

时间线（6 个提交，两个只读副本 r1/r2，等待预算 2 个 tick）：

  LSN1 a=10, idx/a      LSN4 c=30, idx/c
  LSN2 b=20, idx/b      LSN5 d=40
  LSN3 a=11（覆盖 a）    LSN6 e=50, idx/e, z=60

  tick1  r1 只投递 LSN3/4/5（前一批 LSN1/2 缺失 -> 一条都应用不了）
         r2 投递 LSN1/2（连续应用到 2）
         同时发出 q1..q5 五个读请求
  tick2  r1 补 LSN1（只能应用到 1，LSN2 仍缺）；等待者继续等
  tick3  r1 补 LSN2 -> 缺口闭合，连续追到 5（LSN6 仍未投递）
         r2 补 LSN3/4 -> 追到 4；代理在预算用尽前重评等待队列
  tick4  r1 才收到 LSN6；预算耗尽（2 tick）的 q5 被明确失败，
         迟到的日志救不回已做出的失败裁决
"""

from __future__ import annotations

from dataclasses import dataclass

from .replication import Primary, Replica
from .proxy import (
    Decision,
    DecisionStatus,
    Proxy,
    ReadPolicy,
    ReadRequest,
    RoutingMode,
)

WAIT_BUDGET = 2

COMMITS: list[dict[str, object]] = [
    {"a": 10, "idx/a": "page-a"},
    {"b": 20, "idx/b": "page-b"},
    {"a": 11},
    {"c": 30, "idx/c": "page-c"},
    {"d": 40},
    {"e": 50, "idx/e": "page-e", "z": 60},
]

REQUESTS: list[ReadRequest] = [
    ReadRequest("q1", frozenset({"b"}), 2, ReadPolicy.GO_PRIMARY),       # 策略按模式覆盖
    ReadRequest("q2", frozenset({"c"}), 4, ReadPolicy.GO_PRIMARY),
    ReadRequest("q3", frozenset({"a"}), 3, ReadPolicy.GO_PRIMARY),
    ReadRequest("q4", frozenset({"d"}), 5, ReadPolicy.GO_PRIMARY),
    ReadRequest("q5", frozenset({"z"}), 6, ReadPolicy.GO_PRIMARY),
]


@dataclass(frozen=True)
class RywCheck:
    request_id: str
    replica: str
    key: str
    read_lsn: int
    served_version: int
    value: object


@dataclass
class WorkloadResult:
    mode: RoutingMode
    primary: Primary
    replicas: dict[str, Replica]
    proxy: Proxy
    decisions: list[Decision]
    ryw_checks: list[RywCheck]

    @property
    def stats(self):
        return self.proxy.stats


def build_primary() -> Primary:
    primary = Primary()
    for writes in COMMITS:
        primary.write(writes)
    return primary


def _policy_for(mode: RoutingMode) -> ReadPolicy:
    if mode is RoutingMode.LOW_LATENCY:
        # 低延迟首选：副本不可见立即转主，绝不排队等待
        return ReadPolicy.GO_PRIMARY
    # 优先节省主库容量：先在副本等候，超时再明确失败，绝不转主
    return ReadPolicy.WAIT_FAIL_PRIMARY


def value_at(primary: Primary, key: str, lsn: int) -> object | None:
    """主库 WAL 中 key 在指定 LSN 时刻的取值（正确性基准）。"""
    value = None
    for rec in primary.wal[:lsn]:
        if key in rec.writes:
            value = rec.writes[key]
    return value


def run_workload(mode: RoutingMode) -> WorkloadResult:
    primary = build_primary()
    r1 = Replica("r1")
    r2 = Replica("r2")
    replicas = {"r1": r1, "r2": r2}
    proxy = Proxy(primary, replicas, wait_budget_ticks=WAIT_BUDGET)
    policy = _policy_for(mode)

    decisions: list[Decision] = []
    checks: list[RywCheck] = []

    def check_ryw(decision: Decision) -> None:
        if decision.status is not DecisionStatus.SERVED_REPLICA:
            return
        req = next(r for r in REQUESTS if r.request_id == decision.request_id)
        rep = replicas[decision.target]
        for key in req.keys:
            ver = rep.key_versions[key]
            # 读己之写：服务副本上该数据项的版本必须已包含请求声明的读版本
            assert ver >= req.read_lsn, (
                f"{req.request_id} 读到陈旧数据: {key} 版本 {ver} < {req.read_lsn}"
            )
            # 副本取值必须与主库在该版本时刻的 WAL 内容一致
            assert rep.data[key] == value_at(primary, key, ver)
            checks.append(RywCheck(
                req.request_id, rep.name, key, req.read_lsn, ver, rep.data[key],
            ))

    # ---- tick1：乱序投递 + 发请求 ------------------------------------
    r1.deliver([primary.record(3), primary.record(4), primary.record(5)])
    r2.deliver([primary.record(1), primary.record(2)])
    r1.apply_available()
    r2.apply_available()

    for template in REQUESTS:
        req = ReadRequest(template.request_id, template.keys,
                          template.read_lsn, policy)
        check_ryw(proxy.handle(req, now_tick=1))

    # ---- tick2：r1 只补到 LSN1，缺口仍在 ------------------------------
    r1.deliver(primary.record(1))
    r1.apply_available()
    for d in proxy.tick(now_tick=2):
        check_ryw(d)

    # ---- tick3：缺口闭合，等待队列到预算时刻重评 ----------------------
    r1.deliver(primary.record(2))
    r2.deliver([primary.record(3), primary.record(4)])
    r1.apply_available()
    r2.apply_available()
    for d in proxy.tick(now_tick=3):
        check_ryw(d)

    # ---- tick4：LSN6 迟到 ---------------------------------------------
    r1.deliver(primary.record(6))
    r1.apply_available()
    for d in proxy.tick(now_tick=4):
        check_ryw(d)

    decisions = list(proxy.decisions_log)
    return WorkloadResult(mode, primary, replicas, proxy, decisions, checks)
