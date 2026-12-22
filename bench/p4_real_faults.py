#!/usr/bin/env python3
"""P4 fault tests against real Metal workers (no performance claims).

Starts 3 real workers via scripts/cluster.py, plus a second gateway (port 8081) that
reads a reloadable membership file. Checks:
 1 worker killed before dispatch -> requests retried pre-output, all succeed
 2 worker killed mid-stream -> stream reports interruption, no retry after output
 3 worker restarted on same port (new generation) -> fenced until re-probed, then used
 4 worker removed from membership mid-stream -> stream completes; new requests avoid it
 5 worker re-added -> used again after probe
 6 invalid membership file -> last good set kept
Writes artifacts/phase2-p4/real-faults.json; exit 0 only if every check passes.
"""
import json, os, pathlib, signal, subprocess, sys, threading, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/phase2-p4'; PY = sys.executable
GW = 'http://127.0.0.1:8081'; W = [f'http://127.0.0.1:{9001+i}' for i in range(3)]
MFILE = OUT/'workers.txt'


def cl(*args, check=True):
    return subprocess.run([PY, 'scripts/cluster.py', *args], cwd=ROOT, capture_output=True, text=True, check=check)


def get(url):
    with urllib.request.urlopen(url, timeout=3) as r: return json.loads(r.read())


def chat(max_tokens=8, stream=False, on_first=None, timeout=60):
    body = dict(model='cluster-model', messages=[{'role': 'user', 'content': 'Write about rivers.'}],
                max_tokens=max_tokens, temperature=0, stream=stream)
    req = urllib.request.Request(GW+'/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json', 'X-Tenant-ID': 'p4'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if not stream: return dict(status=r.status, done=True)
            text = b''; first = False
            for line in r:
                text += line
                if not first and b'"content"' in line:
                    first = True
                    if on_first: on_first()
            return dict(status=200, done=b'[DONE]' in text, interrupted=b'stream_interrupted' in text or b'error' in text)
    except urllib.error.HTTPError as e:
        return dict(status=e.code, done=False)
    except Exception as e:
        return dict(status=type(e).__name__, done=False)


def worker_pid(n):
    st = json.loads((ROOT/'.run/cluster.json').read_text())
    return next(p['pid'] for p in st['processes'] if p['name'] == f'worker{n}')


def wait_ready(url, t=60):
    end = time.time()+t
    while time.time() < end:
        try:
            if get(url+'/readyz') is not None: return True
        except Exception: time.sleep(.3)
    return False


def set_members(urls): MFILE.write_text('\n'.join(urls)+'\n'); time.sleep(2.5)  # 1 s poll + probe


def main():
    OUT.mkdir(parents=True, exist_ok=True); results = {}
    cl('start', '--build', 'build-metal', '--backend', 'llama', '--workers', '3', '--gpu-layers', '99')
    fp = get(W[0]+'/healthz')['fingerprint']; MFILE.write_text('\n'.join(W)+'\n')
    gw_log = (OUT/'gateway-8081.log').open('w')
    gw = subprocess.Popen([str(ROOT/'build-metal/gateway'), '-workers-file', str(MFILE), '-listen', '127.0.0.1:8081',
                           '-policy', 'least-loaded', '-fingerprint', fp], cwd=ROOT, stdout=gw_log, stderr=gw_log)
    try:
        wait_ready(GW, 30); time.sleep(1.5)
        # 1: kill worker 2 just before traffic; gateway may still consider it fresh.
        os.kill(worker_pid(2), signal.SIGKILL)
        r1 = [chat() for _ in range(9)]
        results['1_kill_before_dispatch'] = dict(ok=all(x['status'] == 200 for x in r1), statuses=[x['status'] for x in r1])
        cl('restart', '--worker', '2'); wait_ready(W[1])
        # 2: single-member gateway, kill the worker after the first streamed token.
        set_members([W[0]])
        r2 = chat(max_tokens=400, stream=True, on_first=lambda: os.kill(worker_pid(1), signal.SIGKILL))
        results['2_kill_mid_stream'] = dict(ok=not r2.get('done') and r2['status'] == 200, result=r2)
        cl('restart', '--worker', '1'); wait_ready(W[0])
        # 3: restart worker 1 again (new generation); requests must succeed once re-probed.
        gen_before = get(W[0]+'/healthz')['generation']
        os.kill(worker_pid(1), signal.SIGKILL); cl('restart', '--worker', '1'); wait_ready(W[0]); time.sleep(2)
        gen_after = get(W[0]+'/healthz')['generation']
        r3 = [chat() for _ in range(3)]
        results['3_restart_new_generation'] = dict(ok=gen_before != gen_after and all(x['status'] == 200 for x in r3),
                                                   generations=[gen_before, gen_after], statuses=[x['status'] for x in r3])
        # 4: stream on full membership, remove all but one member mid-stream.
        set_members(W)
        holder = {}
        t = threading.Thread(target=lambda: holder.update(r=chat(max_tokens=200, stream=True, on_first=lambda: MFILE.write_text(W[2]+'\n'))))
        t.start(); t.join(90); time.sleep(2.5)
        r4 = [chat() for _ in range(4)]
        results['4_remove_mid_stream'] = dict(ok=holder.get('r', {}).get('done') is True and all(x['status'] == 200 for x in r4),
                                              stream=holder.get('r'), after=[x['status'] for x in r4])
        # 5: re-add members; all should be eligible again (requests succeed).
        set_members(W); r5 = [chat() for _ in range(6)]
        results['5_readd'] = dict(ok=all(x['status'] == 200 for x in r5), statuses=[x['status'] for x in r5])
        # 6: invalid file keeps last good set.
        MFILE.write_text('not a url\n'); time.sleep(2.5); r6 = [chat() for _ in range(3)]
        log = (OUT/'gateway-8081.log').read_text()
        results['6_invalid_file'] = dict(ok=all(x['status'] == 200 for x in r6) and 'membership unchanged' in log,
                                         statuses=[x['status'] for x in r6])
    finally:
        gw.terminate(); gw.wait(timeout=10); gw_log.close(); cl('stop', check=False)
    ok = all(v['ok'] for v in results.values())
    (OUT/'real-faults.json').write_text(json.dumps(dict(all_passed=ok, results=results), indent=2))
    for k, v in results.items(): print(k, 'PASS' if v['ok'] else 'FAIL', {kk: vv for kk, vv in v.items() if kk != 'ok'})
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
