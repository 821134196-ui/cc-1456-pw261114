#!/usr/bin/env python3
"""演示：可控回放下的读己之写，以及两种路由偏好的代价对比。

运行：python3 demo.py
"""

from __future__ import annotations

from rep_lab.replication import Primary, Replica
from rep_lab.proxy import (
    DecisionStatus,
    Proxy,
    ReadPolicy,
    ReadRequest,
    RoutingMode,
    naive_max_lsn_choice,
    snapshot_at,
)
from rep_lab.scenario import run_workload


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def demo_max_lsn_trap() -> None:
    section("陷阱：只看最新回报编号（received_max_lsn）会选中陈旧副本")
    primary = Primary()
    for writes in [{"a": 1}, {"b": 2}, {"a": 9}, {"idx/a": "page-new"}]:
        primary.write(writes)

    r1, r2 = Replica("r1"), Replica("r2")
    # r1 先收到后一批（LSN3/4），前一批 LSN1/2 缺失 -> 一条都应用不了
    r1.deliver([primary.record(3), primary.record(4)])
    r1.apply_available()
    # r2 只有前一批，但连续应用到 LSN2
    r2.deliver([primary.record(1), primary.record(2)])
    r2.apply_available()

    for r in (r1, r2):
        rep = r.report()
        print(f"  {r.name}: applied_lsn={rep.applied_lsn:<2} "
              f"received_max_lsn={rep.received_max_lsn:<2} 缺口={rep.has_gap}")

    keys = frozenset({"b"})
    req = ReadRequest("read-b@LSN2", keys, 2, ReadPolicy.FAIL_PRIMARY)
    naive = naive_max_lsn_choice({"r1": r1, "r2": r2})
    print(f"\n  朴素代理按最新回报编号选 -> {naive.name}")
    print(f"    can_serve? {naive.can_serve(keys, req.read_lsn)}，"
          f"该副本里根本没有 b -> 转发历史查询会读到空洞/陈旧数据")

    proxy = Proxy(primary, {"r1": r1, "r2": r2})
    decision = proxy.handle(req, now_tick=0)
    correct = proxy.replicas[decision.target]
    print(f"  本实现按可见前沿选     -> {correct.name} "
          f"(frontier={correct.frontier_for(keys)})，"
          f"取值={correct.read(keys)} == 主库 LSN2 快照="
          f"{snapshot_at(primary, keys, 2)}")

    # 没有任何副本能服务时，FAIL 策略必须明确失败而不是乱转发
    impossible = ReadRequest("read-a@LSN3", frozenset({"a"}), 3,
                             ReadPolicy.FAIL_PRIMARY)
    d2 = proxy.handle(impossible, now_tick=0)
    print(f"  无副本可见时 FAIL 策略 -> {d2.status.value}（不转主、不乱转发）")


def print_timeline(result) -> None:
    print(f"\n  {'请求':<4} {'tick':<5} {'裁决':<16} {'落点':<8} {'等待tick':<8}")
    for d in result.decisions:
        print(f"  {d.request_id:<4} {d.tick:<5} {d.status.value:<16} "
              f"{(d.target or '-'):<8} {d.waited_ticks:<8}")


def print_ryw(result) -> None:
    print("\n  读己之写核验（副本服务版本 >= 读版本，且取值与主库 WAL 一致）：")
    for c in result.ryw_checks:
        print(f"    {c.request_id} @{c.replica}: {c.key} 读版本<={c.read_lsn} "
              f"实际版本={c.served_version} 值={c.value}")


def compare_modes() -> None:
    section("同一负载 × 两种路由偏好：转主与等待的代价对比")
    results = {m: run_workload(m) for m in RoutingMode}

    for mode, result in results.items():
        print(f"\n--- {mode.value} ---")
        print_timeline(result)
        print_ryw(result)

    section("计数对照（每个模式都是完全相同的 5 个读请求）")
    print(f"  {'指标':<26}{'低延迟首选':<16}{'优先节省主库容量':<16}")
    lo = results[RoutingMode.LOW_LATENCY].stats
    sv = results[RoutingMode.SAVE_PRIMARY_CAPACITY].stats
    rows = [
        ("副本服务总数", lo.served_replica, sv.served_replica),
        ("转主次数", lo.served_primary, sv.served_primary),
        ("明确失败", lo.failed, sv.failed),
        ("  其中等待超时失败", lo.wait_then_fail, sv.wait_then_fail),
        ("进入等待队列", lo.waits_started, sv.waits_started),
        ("等待后副本满足", lo.wait_satisfied, sv.wait_satisfied),
        ("等待 tick 累计", lo.wait_ticks_total, sv.wait_ticks_total),
        ("队列峰值", lo.peak_queue, sv.peak_queue),
    ]
    for name, a, b in rows:
        print(f"  {name:<24}{a:<16}{b:<16}")

    section("结论")
    print("  * 低延迟首选（不可见即转主）：等待 0 次，转主 "
          f"{lo.served_primary} 次 —— 用主库容量换延迟。")
    print("  * 优先节省主库容量（先等候、超时再明确失败）：转主 0 次，"
          f"等待 {sv.waits_started} 次、"
          f"累计 {sv.wait_ticks_total} 个 tick，"
          f"{sv.wait_then_fail} 个请求等满预算仍不可见而明确失败。")
    print("  * 两种模式下所有真正落到副本的读都通过读己之写核验；"
          "代理从未依据 received_max_lsn 转发。")


if __name__ == "__main__":
    demo_max_lsn_trap()
    compare_modes()
