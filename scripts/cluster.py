#!/usr/bin/env python3
"""PID records include the process start time to avoid killing a reused PID."""
import argparse,json,os,pathlib,signal,subprocess,sys,time,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1];RUN=ROOT/'.run';STATE=RUN/'cluster.json'
def identity(pid):
    r=subprocess.run(['ps','-p',str(pid),'-o','lstart='],stdout=subprocess.PIPE,text=True)
    return r.stdout.strip()
def alive(p):return bool(p.get('start')) and identity(p['pid'])==p['start']
def stop():
    if not STATE.exists():return
    state=json.loads(STATE.read_text())
    for p in reversed(state['processes']):
        if alive(p):os.kill(p['pid'],signal.SIGTERM)
    until=time.monotonic()+8
    while time.monotonic()<until and any(alive(p) for p in state['processes']):time.sleep(.1)
    for p in state['processes']:
        if alive(p):os.kill(p['pid'],signal.SIGKILL)
    STATE.unlink()
def wait(url):
    end=time.monotonic()+45
    while time.monotonic()<end:
        try:
            with urllib.request.urlopen(url,timeout=1) as r:
                if r.status==200:return
        except Exception:time.sleep(.1)
    raise RuntimeError('readiness timeout: '+url)
def start(a):
    if STATE.exists() and any(alive(p) for p in json.loads(STATE.read_text())['processes']):raise RuntimeError('cluster already running; stop it first')
    RUN.mkdir(exist_ok=True);d=json.loads((ROOT/'dependencies.json').read_text());fp=d['model']['fingerprint'] if a.backend=='llama' else a.backend+'-v1';build=ROOT/a.build;state={'processes':[],'config':vars(a),'fingerprint':fp}
    def launch(name,args):
        with (RUN/(name+'.log')).open('w') as log:p=subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
        state['processes'].append({'name':name,'pid':p.pid,'start':identity(p.pid),'args':args});STATE.write_text(json.dumps(state,indent=2))
    try:
        urls=[]
        for i in range(a.workers):
            port=a.base_port+i;url='http://127.0.0.1:'+str(port);urls.append(url)
            launch('worker'+str(i+1),[str(build/'worker'),'--port',str(port),'--backend',a.backend,'--fingerprint',fp,'--model',str(ROOT/'models/model.gguf'),'--slots',str(a.slots),'--context',str(a.context),'--budget',str(a.budget),'--chunk',str(a.chunk),'--cache',a.cache,'--gpu-layers',str(a.gpu_layers),'--tick-ms',str(a.tick_ms),'--whole-chunks',a.whole_chunks])
            wait(url+'/readyz')
        launch('gateway',[str(build/'gateway'),'-workers',','.join(urls),'-listen','127.0.0.1:'+str(a.port),'-policy',a.policy,'-fingerprint',fp,'-worker-slots',str(a.slots),'-serving-config',f"c{a.chunk}-b{a.budget}-w{1 if a.whole_chunks=='on' else 0}"]);wait('http://127.0.0.1:'+str(a.port)+'/readyz');print('Ready: http://127.0.0.1:'+str(a.port))
    except BaseException:stop();raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['start','stop','kill','restart']);p.add_argument('--workers',type=int,default=3);p.add_argument('--worker',type=int,default=1);p.add_argument('--backend',choices=['fake','reference','llama'],default='fake');p.add_argument('--build',default='build');p.add_argument('--policy',choices=['round-robin','least-loaded','prefix-only','prefix-load','ttft-aware'],default='prefix-load');p.add_argument('--base-port',type=int,default=9001);p.add_argument('--port',type=int,default=8080);p.add_argument('--slots',type=int,default=8);p.add_argument('--context',type=int,default=2048);p.add_argument('--budget',type=int,default=128);p.add_argument('--chunk',type=int,default=32);p.add_argument('--gpu-layers',type=int,default=0);p.add_argument('--cache',choices=['on','off'],default='on');p.add_argument('--tick-ms',type=int,default=0);p.add_argument('--whole-chunks',choices=['on','off'],default='off');a=p.parse_args()
    if a.action=='stop':stop()
    elif a.action=='start':
        if not 1<=a.workers<=8:p.error('workers must be 1..8')
        start(a)
    else:
        state=json.loads(STATE.read_text());record=next(p for p in state['processes'] if p['name']=='worker'+str(a.worker))
        if a.action=='kill':
            if alive(record):os.kill(record['pid'],signal.SIGKILL)
        else:
            if alive(record):raise RuntimeError('worker still alive')
            with (RUN/(record['name']+'.log')).open('a') as log:proc=subprocess.Popen(record['args'],cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
            record.update(pid=proc.pid,start=identity(proc.pid));STATE.write_text(json.dumps(state,indent=2))
