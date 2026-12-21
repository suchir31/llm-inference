#!/usr/bin/env python3
"""Record a process crash, explicit stream interruption, and health recovery."""
import json,pathlib,subprocess,sys,time,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
def get(url,body=None):return urllib.request.urlopen(urllib.request.Request(url,json.dumps(body).encode() if body is not None else None,{'Content-Type':'application/json'}),timeout=15)
def run():
    out=ROOT/'bench/results/failure';out.mkdir(parents=True,exist_ok=True);timeline=[]
    start=time.monotonic()
    def event(name,**kw):timeline.append({'event':name,'seconds':time.monotonic()-start,**kw})
    subprocess.run([sys.executable,'scripts/cluster.py','start','--tick-ms','10'],cwd=ROOT,check=True)
    try:
        body={'model':'cluster-model','messages':[{'role':'user','content':'Explain inference.'}],'max_tokens':1000,'stream':True}
        r=get('http://127.0.0.1:8080/v1/chat/completions',body);first=r.readline();assert b'chat.completion.chunk' in first;event('first_token')
        target=None
        for i in range(3):
            with get('http://127.0.0.1:'+str(9001+i)+'/healthz') as h:
                if json.load(h)['active']:target=i+1;break
        assert target is not None;event('kill',worker=target);subprocess.run([sys.executable,'scripts/cluster.py','kill','--worker',str(target)],cwd=ROOT,check=True)
        rest=r.read().decode();r.close();assert 'stream_interrupted' in rest and '[DONE]' not in rest;event('stream_interrupted')
        for _ in range(120):
            with get('http://127.0.0.1:8080/metrics') as metrics:text=metrics.read().decode()
            marker='cluster_gateway_worker_healthy{worker="http://127.0.0.1:'+str(9000+target)+'"} 0'
            if marker in text:break
            time.sleep(.05)
        else:raise RuntimeError('health detection timeout')
        event('worker_marked_unhealthy')
        body.update(max_tokens=4,stream=False)
        with get('http://127.0.0.1:8080/v1/chat/completions',body) as h:assert json.load(h)['usage']['completion_tokens']==4
        event('new_request_success')
        subprocess.run([sys.executable,'scripts/cluster.py','restart','--worker',str(target)],cwd=ROOT,check=True)
        for _ in range(100):
            try:
                with get('http://127.0.0.1:'+str(9000+target)+'/readyz') as h:
                    if h.status==200:break
            except Exception:time.sleep(.05)
        event('replacement_ready')
        for _ in range(120):
            with get('http://127.0.0.1:8080/metrics') as metrics:text=metrics.read().decode()
            marker='cluster_gateway_worker_healthy{worker="http://127.0.0.1:'+str(9000+target)+'"} 1'
            if marker in text:break
            time.sleep(.05)
        else:raise RuntimeError('recovery detection timeout')
        event('replacement_routable')
        with get('http://127.0.0.1:8080/v1/chat/completions',body) as h:assert json.load(h)['usage']['completion_tokens']==4
        event('post_restart_request_success')
        (out/'timeline.json').write_text(json.dumps(timeline,indent=2));print(json.dumps(timeline,indent=2))
    finally:subprocess.run([sys.executable,'scripts/cluster.py','stop'],cwd=ROOT,check=True)
if __name__=='__main__':run()
