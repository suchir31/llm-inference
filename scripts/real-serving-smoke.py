#!/usr/bin/env python3
"""Real-model HTTP/SSE smoke on isolated ports; always cleans up its own processes."""
import concurrent.futures
import json
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]


def request(url, body=None):
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=30)


def wait(url):
    end = time.monotonic()+60
    while time.monotonic()<end:
        try:
            with request(url) as r:
                if r.status==200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(.1)
    raise RuntimeError('readiness timeout')


def main():
    build = ROOT/sys.argv[1]
    gpu = sys.argv[2]
    fingerprint = json.loads((ROOT/'dependencies.json').read_text())['model']['fingerprint']
    processes = []
    worker, gateway = 'http://127.0.0.1:19181', 'http://127.0.0.1:19180'
    def start(args):
        processes.append(subprocess.Popen(args,cwd=ROOT,stdout=sys.stderr,stderr=sys.stderr))
    def body(stream=True, maximum=32):
        return dict(model='cluster-model',messages=[dict(role='user',content='Explain why leaves change color in autumn. Mention chlorophyll.')],
                    max_tokens=maximum,stream=stream)
    def stream_once():
        events=[]; done=0
        with request(gateway+'/v1/chat/completions',body()) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                payload=line[6:].strip()
                if payload==b'[DONE]':
                    done+=1
                else:
                    event=json.loads(payload.decode('utf-8',errors='strict'))
                    assert 'error' not in event,event
                    events.append(event)
        assert done==1 and events
        usage=events[-1]['usage']
        assert 0<usage['completion_tokens']<=32 and usage['prompt_tokens']>0
        assert events[-1]['choices'][0]['finish_reason'] in ('stop','length')
        return dict(usage=usage,reused=events[-1]['x_cluster']['reused_tokens'],events=len(events))
    try:
        start([str(build/'worker'),'--port','19181','--backend','llama','--model',str(ROOT/'models/model.gguf'),
               '--fingerprint',fingerprint,'--gpu-layers',gpu])
        wait(worker+'/readyz')
        start([str(build/'gateway'),'-listen','127.0.0.1:19180','-workers',worker,'-fingerprint',fingerprint])
        wait(gateway+'/readyz')
        first=stream_once();second=stream_once()
        assert second['reused']>0
        with request(gateway+'/v1/chat/completions',body(False)) as response:
            nonstream=json.load(response)
        assert 0<nonstream['usage']['completion_tokens']<=32
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            concurrent_results=list(pool.map(lambda _:stream_once(),range(2)))
        with request(gateway+'/v1/chat/completions',body(True,512)) as response:
            assert response.readline().startswith(b'data: ')
        end=time.monotonic()+10
        while time.monotonic()<end:
            with request(worker+'/healthz') as response:
                status=json.load(response)
            if status['active']==0 and status['queued']==0:
                break
            time.sleep(.05)
        else:
            raise RuntimeError('disconnect did not reclaim active/queued work')
        print(json.dumps(dict(type='summary',comparisons=6,failures=0,
            checks=['cold_stream','cached_stream','nonstream','concurrent_stream_1','concurrent_stream_2','disconnect_cleanup'],
            first=first,cached=second,concurrent=concurrent_results)))
        return 0
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait()


if __name__=='__main__':
    sys.exit(main())
