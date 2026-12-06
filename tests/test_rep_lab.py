import unittest

from rep_lab.replication import Primary, Replica
from rep_lab.proxy import (
    Decision,
    DecisionStatus,
    Proxy,
    ReadPolicy,
    ReadRequest,
    RoutingMode,
    naive_max_lsn_choice,
    snapshot_at,
)
from rep_lab.scenario import (
    COMMITS,
    REQUESTS,
    WAIT_BUDGET,
    run_workload,
    value_at,
)


def make_primary(n: int = 6) -> Primary:
    p = Primary()
    for writes in COMMITS[:n]:
        p.write(writes)
    return p


class TestReplication(unittest.TestCase):
    def test_primary_wal_is_gap_free(self):
        p = make_primary()
        self.assertEqual([r.lsn for r in p.wal], [1, 2, 3, 4, 5, 6])
        self.assertEqual(p.applied_lsn, 6)
        self.assertEqual(p.data["a"], 11)  # 后写覆盖先写

    def test_out_of_order_delivery_blocks_frontier(self):
        """后一批索引页先到、前一批提交缺失时，可见前沿不得前进。"""
        p = make_primary()
        r = Replica("r")
        r.deliver([p.record(3), p.record(4), p.record(5)])
        applied = r.apply_available()

        self.assertEqual(applied, 0)
        self.assertEqual(r.applied_lsn, 0)
        self.assertEqual(r.received_max_lsn, 5)
        self.assertTrue(r.report().has_gap)
        self.assertEqual(r.data, {})  # 一条都没生效

        # 补齐 LSN1 后仍被 LSN2 卡住
        r.deliver(p.record(1))
        self.assertEqual(r.apply_available(), 1)
        self.assertEqual(r.applied_lsn, 1)

        # LSN2 补齐 -> 缺口闭合，一路追到已投递的 LSN5
        r.deliver(p.record(2))
        self.assertEqual(r.apply_available(), 4)
        self.assertEqual(r.applied_lsn, 5)
        self.assertFalse(r.report().has_gap)

    def test_manual_play_skips_out_of_order(self):
        p = make_primary()
        r = Replica("r")
        for rec in p.wal[:4]:
            r.deliver(rec)
        # 刻意先放后一批
        self.assertEqual(r.play([3, 4, 1, 2]), 2)  # 只有 1、2 能应用
        self.assertEqual(r.applied_lsn, 2)
        self.assertEqual(r.play([3, 4]), 2)
        self.assertEqual(r.applied_lsn, 4)

    def test_key_wise_frontier(self):
        p = make_primary()
        r = Replica("r")
        for rec in p.wal[:4]:
            r.deliver(rec)
        r.apply_available()
        # a 的瓶颈版本是 LSN3（覆盖写），b 是 LSN2，c 是 LSN4
        self.assertEqual(r.frontier_for(frozenset({"a"})), 3)
        self.assertEqual(r.frontier_for(frozenset({"a", "b"})), 2)
        self.assertEqual(r.frontier_for(frozenset({"c"})), 4)
        self.assertIsNone(r.frontier_for(frozenset({"d"})))  # 未出现的数据项
        self.assertEqual(r.frontier_for(frozenset()), 4)      # 空集合 -> 全库前沿
        self.assertFalse(r.can_serve(frozenset({"a"}), 4))
        self.assertTrue(r.can_serve(frozenset({"a"}), 3))


class TestProxyPolicy(unittest.TestCase):
    def setUp(self):
        self.p = make_primary()
        self.r1 = Replica("r1")  # 只有 LSN3..5 且一条都应用不了
        self.r1.deliver([self.p.record(3), self.p.record(4), self.p.record(5)])
        self.r1.apply_available()
        self.r2 = Replica("r2")  # 连续到 LSN2
        self.r2.deliver([self.p.record(1), self.p.record(2)])
        self.r2.apply_available()
        self.proxy = Proxy(self.p, {"r1": self.r1, "r2": self.r2})

    def test_naive_max_lsn_picks_stale_replica(self):
        naive = naive_max_lsn_choice({"r1": self.r1, "r2": self.r2})
        self.assertEqual(naive.name, "r1")
        self.assertEqual(naive.applied_lsn, 0)
        # 前沿感知的正确选择是 r2
        req = ReadRequest("x", frozenset({"b"}), 2, ReadPolicy.FAIL_PRIMARY)
        decision = self.proxy.handle(req, now_tick=0)
        self.assertEqual(decision.status, DecisionStatus.SERVED_REPLICA)
        self.assertEqual(decision.target, "r2")

    def test_explicit_failure_never_touches_primary(self):
        req = ReadRequest("x", frozenset({"c"}), 4, ReadPolicy.FAIL_PRIMARY)
        d = self.proxy.handle(req, now_tick=0)
        self.assertEqual(d.status, DecisionStatus.FAILED)
        self.assertEqual(self.proxy.stats.served_primary, 0)
        self.assertEqual(self.proxy.stats.failed, 1)

    def test_go_primary_redirects(self):
        req = ReadRequest("x", frozenset({"c"}), 4, ReadPolicy.GO_PRIMARY)
        d = self.proxy.handle(req, now_tick=0)
        self.assertEqual(d.status, DecisionStatus.SERVED_PRIMARY)
        self.assertEqual(d.target, "primary")
        self.assertEqual(self.proxy.stats.served_primary, 1)

    def test_wait_then_served_after_gap_closes(self):
        req = ReadRequest("x", frozenset({"c"}), 4,
                          ReadPolicy.WAIT_FAIL_PRIMARY)
        d = self.proxy.handle(req, now_tick=1)
        self.assertEqual(d.status, DecisionStatus.WAITING)
        self.assertEqual(self.proxy.stats.waits_started, 1)

        # tick2 仍缺 LSN2：继续等
        self.r1.deliver(self.p.record(1))
        self.r1.apply_available()
        self.assertEqual(self.proxy.tick(2), [])

        # tick3 缺口闭合：等待者由副本满足
        self.r1.deliver(self.p.record(2))
        self.r1.apply_available()
        resolved = self.proxy.tick(3)
        self.assertEqual(len(resolved), 1)
        self.assertEqual(resolved[0].status, DecisionStatus.SERVED_REPLICA)
        self.assertEqual(resolved[0].waited_ticks, 2)
        self.assertEqual(self.proxy.stats.served_primary, 0)
        self.assertEqual(self.proxy.stats.wait_satisfied, 1)

    def test_wait_times_out_to_explicit_failure(self):
        proxy = Proxy(self.p, {"r1": self.r1, "r2": self.r2},
                      wait_budget_ticks=1)
        req = ReadRequest("x", frozenset({"z"}), 6,
                          ReadPolicy.WAIT_FAIL_PRIMARY)
        proxy.handle(req, now_tick=1)
        # tick2 在预算内（deadline=2，now>2 才超时）：继续等
        self.assertEqual(proxy.tick(2), [])
        # tick3 预算耗尽，且 z 始终不可见 -> 明确失败，不转主
        [d] = proxy.tick(3)
        self.assertEqual(d.status, DecisionStatus.FAILED)
        self.assertEqual(d.waited_ticks, 1)  # 按预算封顶，而非实际经过的 tick
        self.assertEqual(proxy.stats.served_primary, 0)
        self.assertEqual(proxy.stats.failed, 1)
        self.assertEqual(proxy.stats.wait_then_fail, 1)


class TestWorkloadModes(unittest.TestCase):
    def test_low_latency_mode_counts(self):
        r = run_workload(RoutingMode.LOW_LATENCY)
        s = r.proxy.stats
        self.assertEqual(s.waits_started, 0)
        self.assertEqual(s.peak_queue, 0)
        self.assertEqual(s.served_primary, 4)   # q2..q5
        self.assertEqual(s.served_replica, 1)   # q1 在 r2 直接命中
        self.assertEqual(s.failed, 0)

    def test_save_capacity_mode_counts(self):
        r = run_workload(RoutingMode.SAVE_PRIMARY_CAPACITY)
        s = r.proxy.stats
        self.assertEqual(s.served_primary, 0)          # 绝不转主
        self.assertEqual(s.waits_started, 4)
        self.assertEqual(s.wait_satisfied, 3)          # q2/q3/q4 缺口闭合后满足
        self.assertEqual(s.wait_then_fail, 1)          # q5 的 LSN6 迟到
        self.assertEqual(s.failed, 1)
        self.assertEqual(s.peak_queue, 4)
        self.assertEqual(s.wait_ticks_total, 8)        # 三个满足各 2 + 超时封顶 2
        self.assertEqual(s.served_replica, 4)          # q1 即时 + 等待满足 3

    def test_read_your_writes_invariant(self):
        for mode in RoutingMode:
            result = run_workload(mode)
            for c in result.ryw_checks:
                self.assertGreaterEqual(c.served_version, c.read_lsn)
                self.assertEqual(
                    c.value, value_at(result.primary, c.key, c.served_version)
                )

    def test_replica_never_serves_stale_read(self):
        """任何副本裁决都必须满足 frontier >= read_lsn。"""
        result = run_workload(RoutingMode.SAVE_PRIMARY_CAPACITY)
        for d in result.decisions:
            if d.status is DecisionStatus.SERVED_REPLICA:
                req = next(q for q in REQUESTS
                           if q.request_id == d.request_id)
                rep = result.replicas[d.target]
                self.assertTrue(rep.can_serve(req.keys, req.read_lsn))

    def test_snapshot_helper_matches_wal(self):
        p = make_primary()
        snap = snapshot_at(p, frozenset({"a", "b"}), 2)
        self.assertEqual(snap, {"a": 10, "b": 20})
        self.assertEqual(value_at(p, "a", 3), 11)
        self.assertIsNone(value_at(p, "z", 3))

    def test_waiter_queued_on_frontier_not_report_number(self):
        """入队副本也按前沿/在途日志挑选，绝不按回报最大编号。"""
        r = run_workload(RoutingMode.SAVE_PRIMARY_CAPACITY)
        waiting = [d for d in r.decisions
                   if d.status == DecisionStatus.WAITING]
        # q2(c@4)/q4(d@5)/q5(z@6) 都挂在在途日志更多的 r1；q3(a@3) 挂 r2
        owners = {d.request_id: d.target for d in waiting}
        self.assertEqual(owners, {"q2": "r1", "q3": "r2",
                                  "q4": "r1", "q5": "r1"})
        # 结束后队列必须清空，代理层无残留登记
        self.assertEqual(r.proxy._waiters, {})
        self.assertEqual(sum(rep.waiter_count
                             for rep in r.replicas.values()), 0)

    def test_replica_queue_peak_stats(self):
        r = run_workload(RoutingMode.SAVE_PRIMARY_CAPACITY)
        self.assertEqual(r.proxy.stats.replica_peak_queue, {"r1": 3, "r2": 1})
        # 低延迟模式从不入队 -> 峰值字典保持为空
        lo = run_workload(RoutingMode.LOW_LATENCY)
        self.assertEqual(lo.proxy.stats.replica_peak_queue, {})
        self.assertEqual(lo.proxy.stats.peak_queue, 0)


if __name__ == "__main__":
    unittest.main()
