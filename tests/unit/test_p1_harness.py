import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]/'bench'))
import p1_host  # noqa: E402
import p1_workloads as w  # noqa: E402


def good_sample(**over):
    s = dict(ac_power=True, thermal_state=0, pressure_level=1, swap_used_mib=100.,
             vm=dict(available_estimate_bytes=8*1024**3, swapouts=10),
             background_cpu_max=5., background_cpu_sum=20.)
    s.update(over)
    return s


class HostGateTests(unittest.TestCase):
    def test_nominal_host_passes(self):
        self.assertEqual(p1_host.invalid_reasons(good_sample()), [])

    def test_unknown_conditions_fail(self):
        r = p1_host.invalid_reasons(dict(vm={}))
        self.assertEqual(len(r), 6)

    def test_three_workers_need_more_memory(self):
        s = good_sample(vm=dict(available_estimate_bytes=int(3.5*1024**3)))
        self.assertEqual(p1_host.invalid_reasons(s, workers=1), [])
        self.assertIn('insufficient free+inactive memory estimate', p1_host.invalid_reasons(s, workers=3))

    def test_swap_growth_and_swapouts_invalidate_run(self):
        base = good_sample()
        after = good_sample(swap_used_mib=200., vm=dict(available_estimate_bytes=8*1024**3, swapouts=11))
        r = p1_host.invalid_reasons(after, baseline=base)
        self.assertIn('swap grew over 64 MiB', r)
        self.assertIn('swapouts occurred during run', r)

    def test_parse_vm(self):
        text = ('Mach Virtual Memory Statistics: (page size of 16384 bytes)\n'
                'Pages free:                               10.\nPages inactive:   6.\nSwapouts:   3.\n')
        v = p1_host.parse_vm(text)
        self.assertEqual(v['available_estimate_bytes'], 16*16384)
        self.assertEqual(v['swapouts'], 3)
        self.assertEqual(p1_host.parse_vm('garbage'), {})


class WorkloadTests(unittest.TestCase):
    def test_trace_is_seeded_and_deterministic(self):
        a, b = w.make_trace(20, seed=7), w.make_trace(20, seed=7)
        self.assertEqual([r['prompt_sha256'] for r in a], [r['prompt_sha256'] for r in b])
        self.assertNotEqual(a[0]['prompt_sha256'], w.make_trace(20, seed=8)[0]['prompt_sha256'])

    def test_zero_overlap_prompts_are_unique(self):
        rows = w.make_trace(16, overlap=0)
        self.assertEqual(len({r['prompt_sha256'] for r in rows}), 16)

    def test_invalid_bounds(self):
        for kw in (dict(count=0), dict(count=1, overlap=1.5), dict(count=1, tenants=0)):
            with self.assertRaises(ValueError):
                w.make_trace(**kw)
        with self.assertRaises(ValueError):
            w.arrivals(1, 0, 1)

    def test_multi_turn_and_mixed(self):
        mt = w.make_trace(4, kind='multi-turn')
        self.assertTrue(all(len(r['messages']) == 3 for r in mt))
        mixed = w.make_trace(64, kind='mixed', seed=3)
        self.assertGreater(len({r['max_tokens'] for r in mixed}), 1)

    def test_shift_changes_groups(self):
        rows = w.make_trace(16, kind='shift')
        self.assertTrue(set(r['group'] for r in rows[:8]).isdisjoint(r['group'] for r in rows[8:]))

    def test_arrivals_monotone(self):
        for kind in ('fixed', 'poisson', 'bursty'):
            t = w.arrivals(50, 4, 1, kind)
            self.assertEqual(t[0], 0.)
            self.assertTrue(all(x <= y for x, y in zip(t, t[1:])))
        self.assertAlmostEqual(w.arrivals(3, 2, 1)[2], 1.0)

    def test_prefix_overlap_excludes_final_token(self):
        self.assertEqual(w.prefix_overlap([[1, 2, 3], [1, 2, 3]]), [0, 2/3])
        self.assertEqual(w.prefix_overlap([[1, 2], [3, 4]]), [0, 0])

    def test_plan_alternates_order_and_requires_repetitions(self):
        with self.assertRaises(ValueError):
            w.plan('primary', repetitions=4)
        with self.assertRaises(ValueError):
            w.plan('nope')
        p = w.plan('primary')
        n = len(p)//5
        self.assertEqual([c['cell'] for c in p[:n]], list(range(n)))
        self.assertEqual([c['cell'] for c in p[n:2*n]], list(reversed(range(n))))
        self.assertTrue(all(c['concurrency'] == 1 for c in p if c['target'] == 'sequential'))
        self.assertEqual(len(w.plan('pilot')), 8)


if __name__ == '__main__':
    unittest.main()


import dispatch  # noqa: E402


class DispatchTests(unittest.TestCase):
    def test_round_robin(self):
        p = dispatch.Pool(['a', 'b', 'c'], 'round-robin')
        self.assertEqual([p.acquire() for _ in range(4)], ['a', 'b', 'c', 'a'])

    def test_least_loaded_prefers_idle_then_order(self):
        p = dispatch.Pool(['a', 'b'], 'least-loaded')
        self.assertEqual([p.acquire(), p.acquire(), p.acquire()], ['a', 'b', 'a'])
        p.release('a'); p.release('a')
        self.assertEqual(p.acquire(), 'a')


class ServersRunningGateTests(unittest.TestCase):
    def test_loaded_servers_do_not_fail_prestart_memory_budget(self):
        s = good_sample(vm=dict(available_estimate_bytes=int(3.5*1024**3), swapouts=10))
        self.assertTrue(p1_host.invalid_reasons(s, workers=3))
        self.assertEqual(p1_host.invalid_reasons(s, good_sample(), workers=3, servers_running=True), [])
        s['pressure_level'] = 2
        self.assertIn('memory pressure not confirmed normal', p1_host.invalid_reasons(s, workers=3, servers_running=True))
