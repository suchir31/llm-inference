#!/usr/bin/env python3
"""Minimal measured dispatcher for the upstream llama-server pool (P1 baselines).

Policies: round-robin, least-loaded (fewest in-flight). Streams bytes through
unchanged. Per-request dispatch overhead (accept -> upstream response headers
minus upstream-side time is not separable, so both accept->forward and
upstream-header latency are logged) goes to a JSONL file.
"""
import argparse, http.client, http.server, itertools, json, threading, time, urllib.parse

class Pool:
    def __init__(self, urls, policy):
        self.urls, self.policy, self.lock = urls, policy, threading.Lock()
        self.inflight = {u: 0 for u in urls}; self.rr = itertools.cycle(urls)
    def acquire(self):
        with self.lock:
            u = next(self.rr) if self.policy == 'round-robin' else min(self.urls, key=lambda x: (self.inflight[x], self.urls.index(x)))
            self.inflight[u] += 1; return u
    def release(self, u):
        with self.lock: self.inflight[u] -= 1

def handler(pool, log, lock):
    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, *a): pass
        def do_GET(self):
            body = json.dumps(dict(status='ok', inflight=pool.inflight)).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            t0 = time.perf_counter(); body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            url = pool.acquire(); u = urllib.parse.urlparse(url); status = None; nbytes = 0
            try:
                c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
                c.request('POST', self.path, body, {'Content-Type': 'application/json'}); t1 = time.perf_counter()
                r = c.getresponse(); t2 = time.perf_counter(); status = r.status
                self.send_response(r.status)
                for k, v in r.getheaders():
                    if k.lower() not in ('transfer-encoding', 'connection', 'content-length'): self.send_header(k, v)
                self.send_header('Transfer-Encoding', 'chunked'); self.send_header('X-Upstream', url); self.end_headers()
                while True:
                    chunk = r.read1(65536)
                    if not chunk: break
                    nbytes += len(chunk); self.wfile.write(b'%x\r\n%s\r\n' % (len(chunk), chunk)); self.wfile.flush()
                self.wfile.write(b'0\r\n\r\n'); c.close()
            except (OSError, http.client.HTTPException) as e:
                status = status or type(e).__name__
                if not isinstance(status, int):
                    try: self.send_error(502)
                    except OSError: pass
                t1 = t2 = time.perf_counter()
            finally:
                pool.release(url)
                with lock: log.write(json.dumps(dict(upstream=url, status=status, forward_ms=(t1-t0)*1000, upstream_headers_ms=(t2-t1)*1000, total_ms=(time.perf_counter()-t0)*1000, bytes=nbytes))+'\n'); log.flush()
    return H

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--urls', required=True, help='comma-separated upstream base URLs')
    p.add_argument('--policy', choices=['round-robin', 'least-loaded'], default='round-robin')
    p.add_argument('--listen', default='127.0.0.1:8090'); p.add_argument('--log', default='bench/results/dispatch.jsonl')
    a = p.parse_args(); host, port = a.listen.rsplit(':', 1)
    log = open(a.log, 'a'); s = http.server.ThreadingHTTPServer((host, int(port)), handler(Pool(a.urls.split(','), a.policy), log, threading.Lock()))
    s.daemon_threads = True; s.serve_forever()
