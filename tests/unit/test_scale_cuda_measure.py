"""scale_cuda measurement settings (2026-12-23): 60 s runs, 3 reps, multi-process client, median
scaling, per-process CPU limit. Pass thresholds are unchanged and checked here as constants."""
import argparse, pathlib, sys, unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]/'bench'))
import scale_cuda as sc  # noqa: E402


def cfg(**kw):
    a = dict(stage='pilot', dry_run=False, reps=3, requests=0, duration_s=0, cases='AB', budget_gpu_hours=16.0)
    a.update(kw); return sc.Cfg(argparse.Namespace(**a))


def run(system, w, rep, tok, client=20.0, front=10.0, status='ok', ok=100, n=100):
    return {f'B-w{w}-{system}-r{rep}': dict(system=system, workers=w, rep=rep, status=status, output_tok_s=tok,
                                           cpu_client_pct=client, cpu_front_pct=front, successes=ok, requests=n)}


def runs(ours1=(100, 100, 100), ours2=(180, 180, 180), **kw):
    rs = {}
    for r in range(3):
        rs |= run('ours', 1, r, ours1[r]) | run('ours', 2, r, ours2[r]) | run('upstream', 1, r, 50) | run('upstream', 2, r, 100)
    return rs


V = dict(integration_failures=0, integration_comparisons=10)


class Settings(unittest.TestCase):
    def test_thresholds_unchanged(self):
        self.assertEqual((sc.PILOT_SCALING_MIN, sc.PILOT_CPU_MAX_PCT, sc.PILOT_MAX_H), (1.7, 70.0, 1.0))

    def test_pilot_and_full_use_60s_and_3_reps(self):
        for stage in ('pilot', 'all'):
            c = cfg(stage=stage)
            self.assertEqual((c.duration, c.reps), (60, 3))
        self.assertEqual(sc.run_seconds(cfg(), {}), sc.RUN_OVERHEAD_S + 60 + sc.DRAIN_S)

    def test_short_runs_refused_on_gpu_host(self):
        with self.assertRaises(SystemExit): cfg(duration_s=30)
        self.assertEqual(cfg(dry_run=True, duration_s=5).duration, 5)

    def test_same_settings_both_systems(self):
        c = cfg(); xs = sc.cells(c)
        self.assertEqual(len(xs), 12)
        for w in (1, 2):
            sys_ = {x['system'] for x in xs if x['workers'] == w}
            self.assertEqual(sys_, {'ours', 'upstream'})
            self.assertEqual({x['concurrency'] for x in xs if x['workers'] == w}, {8*w})

    def test_client_processes_and_trace_size(self):
        self.assertEqual([sc.client_processes(k) for k in (8, 16, 32, 33)], [2, 4, 8, 9])
        c = cfg(stage='all')
        self.assertEqual(sc.trace_rows(c, dict(case='B', workers=4)), 4*30*60)
        self.assertEqual(sc.trace_rows(cfg(requests=500), dict(case='B', workers=4)), 500)


class Verdict(unittest.TestCase):
    def test_pass(self):
        checks, scale, up, _ = sc.pilot_checks(V, runs(), 3)
        self.assertTrue(all(checks.values()), checks); self.assertAlmostEqual(scale, 1.8); self.assertAlmostEqual(up, 2.0)

    def test_median_not_mean(self):
        # one slow w1 rep: median 100 -> 1.8x passes; mean would give 1.95x; one fast w2 rep can't rescue a low median
        _, scale, _, _ = sc.pilot_checks(V, runs(ours1=(100, 100, 60)), 3); self.assertAlmostEqual(scale, 1.8)
        checks, scale, _, _ = sc.pilot_checks(V, runs(ours2=(160, 160, 400)), 3)
        self.assertAlmostEqual(scale, 1.6); self.assertFalse(checks['ours scaling >= 1.7x'])

    def test_needs_all_12_runs(self):
        rs = runs(); rs.pop('B-w2-ours-r2')
        self.assertFalse(sc.pilot_checks(V, rs, 3)[0]['all runs ok, 0 failed requests'])

    def test_trace_exhausted_is_not_ok(self):
        rs = runs(); rs['B-w2-ours-r1']['status'] = 'trace_exhausted'
        self.assertFalse(sc.pilot_checks(V, rs, 3)[0]['all runs ok, 0 failed requests'])

    def test_cpu_limit_per_process_and_missing(self):
        k = 'client CPU < 70% of a core (each client process)'
        rs = runs(); rs['B-w2-ours-r0']['cpu_client_pct'] = 70.0
        self.assertFalse(sc.pilot_checks(V, rs, 3)[0][k])
        rs = runs(); rs['B-w2-ours-r0']['cpu_client_pct'] = None
        self.assertFalse(sc.pilot_checks(V, rs, 3)[0][k])
        rs = runs(); rs['B-w1-upstream-r0']['cpu_front_pct'] = 75.0
        self.assertFalse(sc.pilot_checks(V, rs, 3)[0]['gateway/dispatcher CPU < 70% of a core'])

    def test_failed_request_fails(self):
        rs = runs(); rs['B-w1-ours-r0']['successes'] = 99
        self.assertFalse(sc.pilot_checks(V, rs, 3)[0]['all runs ok, 0 failed requests'])


if __name__ == '__main__':
    unittest.main()
