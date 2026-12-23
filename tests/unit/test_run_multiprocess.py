#!/usr/bin/env python3
"""bench/run.py multi-process closed loop (2026-12-23): same requests as the single-process client,
duration mode, and CPU parsing helpers. Uses a local fake SSE server; no cluster, no GPU."""
import http.server, json, os, pathlib, socketserver, subprocess, sys, tempfile, threading, unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'bench'))
import p1_workloads  # noqa: E402
import run as runmod  # noqa: E402


class Recorder(http.server.BaseHTTPRequestHandler):
    log, lock, delay_s = [], threading.Lock(), 0.0

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        with Recorder.lock:
            Recorder.log.append(dict(body=body, tenant=self.headers.get('X-Tenant-ID'), timeout=self.headers.get('X-Timeout-Ms')))
        self.send_response(200); self.send_header('Content-Type', 'text/event-stream'); self.end_headers()
        if Recorder.delay_s: threading.Event().wait(Recorder.delay_s)
        for t in range(min(body['max_tokens'], 4)):
            self.wfile.write(b'data: ' + json.dumps({'choices': [{'delta': {'content': f't{t} '}}]}).encode() + b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')

    def log_message(self, *a): pass


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class MultiProcessClient(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = Server(('127.0.0.1', 0), Recorder); cls.url = f'http://127.0.0.1:{cls.srv.server_address[1]}'
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.tmp = tempfile.TemporaryDirectory(); d = pathlib.Path(cls.tmp.name)
        rows = p1_workloads.make_trace(48, 900, groups=24, shared_words=745, unique_words=40, popularity='zipf',
                                       kind='plain', tenant_mode='group')
        cls.trace = d/'trace.jsonl'; cls.trace.write_text(''.join(json.dumps(r)+'\n' for r in rows))

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.tmp.cleanup()

    def client(self, out, *extra):
        Recorder.log.clear()
        p = subprocess.run([sys.executable, 'bench/run.py', '--url', self.url, '--trace', str(self.trace), '--concurrency', '6',
                            '--warmup', '0', '--timeout-ms', '20000', '--state', 'does-not-exist.json',
                            '--output', str(pathlib.Path(self.tmp.name, out)), *extra],
                           cwd=ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        d = pathlib.Path(self.tmp.name, out)
        rows = [json.loads(l) for l in (d/'requests.jsonl').read_text().splitlines()]
        return list(Recorder.log), rows, json.loads((d/'summary.json').read_text())

    def test_old_and_new_clients_send_the_same_requests(self):
        old_sent, old_rows, old_sum = self.client('old')
        new_sent, new_rows, new_sum = self.client('new', '--processes', '3')
        key = lambda s: (json.dumps(s['body'], sort_keys=True), s['tenant'], s['timeout'])
        self.assertEqual(len(old_sent), 48); self.assertEqual(len(new_sent), 48)
        self.assertEqual(sorted(map(key, old_sent)), sorted(map(key, new_sent)))  # identical bodies and headers
        self.assertEqual([(r['id'], r['prompt_sha256']) for r in old_rows], [(r['id'], r['prompt_sha256']) for r in new_rows])
        self.assertEqual(old_sum['successes'], 48); self.assertEqual(new_sum['successes'], 48)
        self.assertEqual(new_sum['client_processes'], 3)
        self.assertEqual(sorted(c['threads'] for c in new_sum['cpu']['client_processes']), [2, 2, 2])
        self.assertEqual(sum(c['requests'] for c in new_sum['cpu']['client_processes']), 48)
        self.assertNotIn('cpu', old_sum)  # the single-process path is unchanged

    def test_new_client_issues_in_index_order(self):
        _, rows, _ = self.client('order', '--processes', '3')
        offsets = [r['send_offset_s'] for r in sorted(rows, key=lambda r: r['id'])]
        self.assertEqual(offsets, sorted(offsets))  # lowest unsent index first, across processes

    def test_cpu_fields_cover_every_process_and_the_coordinator(self):
        _, _, s = self.client('cpu', '--processes', '2', '--cpu-pid', f'self={os.getpid()}')
        cpu = s['cpu']
        self.assertEqual(len(cpu['client_processes']), 2)
        for c in cpu['client_processes']: self.assertIsNotNone(c['cpu_pct']); self.assertGreaterEqual(c['cpu_pct'], 0)
        self.assertAlmostEqual(cpu['client_max_pct'], max([c['cpu_pct'] for c in cpu['client_processes']] + [cpu['coordinator_pct']]))
        self.assertAlmostEqual(cpu['client_total_pct'], sum(c['cpu_pct'] for c in cpu['client_processes']) + cpu['coordinator_pct'])
        self.assertIn('self', cpu['monitored']); self.assertIn('load period', cpu['window'])

    def test_duration_mode_keeps_issuing_then_stops(self):
        Recorder.delay_s = 0.05
        try:
            big = pathlib.Path(self.tmp.name, 'big.jsonl')
            rows = p1_workloads.make_trace(5000, 900, groups=24, shared_words=10, unique_words=5, popularity='zipf',
                                           kind='plain', tenant_mode='group')
            big.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            p = subprocess.run([sys.executable, 'bench/run.py', '--url', self.url, '--trace', str(big), '--concurrency', '4',
                                '--warmup', '0', '--processes', '2', '--duration-s', '2', '--state', 'none.json',
                                '--output', str(pathlib.Path(self.tmp.name, 'dur'))], cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            s = json.loads(pathlib.Path(self.tmp.name, 'dur/summary.json').read_text())
            self.assertFalse(s['duration']['trace_exhausted'])
            self.assertGreater(s['requests'], 20); self.assertLess(s['requests'], 5000)
            self.assertGreaterEqual(s['duration']['last_issue_s'], 1.8); self.assertLess(s['duration']['last_issue_s'], 2.5)
            self.assertGreaterEqual(s['elapsed_s'], 2.0)
        finally:
            Recorder.delay_s = 0.0

    def test_duration_mode_flags_an_exhausted_trace(self):
        _, _, s = self.client('short', '--processes', '2', '--duration-s', '30')
        self.assertTrue(s['duration']['trace_exhausted']); self.assertEqual(s['requests'], 48)

    def test_multi_process_rejects_open_loop(self):
        p = subprocess.run([sys.executable, 'bench/run.py', '--url', self.url, '--processes', '2', '--rate', '5'],
                           cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)


class CpuHelpers(unittest.TestCase):
    def test_parse_proc_stat_handles_spaces_in_the_name(self):
        text = '4242 (my (odd) proc) S 1 4242 4242 0 -1 4194560 100 0 0 0 1234 567 0 0 20 0 9 0 100 1000 50'
        self.assertEqual(runmod.parse_proc_stat(text), 1234 + 567)

    def test_parse_ps_time(self):
        self.assertAlmostEqual(runmod.parse_ps_time('0:01.25'), 1.25)
        self.assertAlmostEqual(runmod.parse_ps_time('01:02:03'), 3723)
        self.assertAlmostEqual(runmod.parse_ps_time('1-00:00:01'), 86401)
        self.assertEqual(runmod.parse_ps_time(''), 0.0)

    def test_cpu_seconds_of_this_process_increases(self):
        a = runmod.cpu_seconds(); sum(i*i for i in range(2_000_000)); b = runmod.cpu_seconds()
        self.assertGreater(b, a)

    def test_cpu_seconds_of_a_missing_process_is_none(self):
        self.assertIsNone(runmod.cpu_seconds(2**22 + 12345))


if __name__ == '__main__':
    unittest.main()
