#!/usr/bin/env python3
"""Bounded open/closed-loop SSE load generator. Only stdlib dependencies.

Multi-process closed loop (2026-12-23): with --processes N > 1 or --duration-s D > 0 the load is
spread over N client processes that share one global request counter, so requests are issued in
the same order (lowest unsent index first, whenever any of the --concurrency slots frees) with the
same prompts and seeds as the single-process closed loop. --duration-s D keeps issuing until D
seconds have passed (then in-flight requests finish). CPU of every client process, of the
coordinating parent and of each --cpu-pid NAME=PID is measured over the load period only, from
/proc/<pid>/stat on Linux (getrusage / ps elsewhere). Without these options the original
single-process code path runs unchanged."""
import argparse,concurrent.futures,hashlib,json,math,multiprocessing,os,pathlib,platform,random,resource,statistics,subprocess,threading,time,urllib.error,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
def workload(kind,i,rng):
    common='You are a careful assistant. Give a brief factual answer. '
    if kind=='unique':return common+str(rng.getrandbits(64))+' Explain caching in one sentence.'
    if kind=='shared':return common*8+' What is a cache?'
    if kind=='multi-turn':return common+'User: What is caching? Assistant: Reusing previous work. User: Give example '+str(i%4)
    if kind=='skewed':return common*8+('hot' if rng.random()<.85 else str(i))+' Explain caching.'
    if kind=='long-prefill':return common*20+' Summarize.'
    if kind=='long-decode':return 'Explain inference scheduling.'
    if kind=='shift':return (common if i%40<20 else 'You are a terse systems engineer. ')*10+' Explain memory.'
    return common+str(i)
def percentile(values,p):
    if not values:return None
    values=sorted(values);return values[max(0,math.ceil(len(values)*p)-1)]
def summary(rows,elapsed,ttft_target,tpot_target):
    ok=[r for r in rows if r['success']];ttft=[r['ttft_ms'] for r in ok if r['ttft_ms'] is not None];tpot=[r['tpot_ms'] for r in ok if r['tpot_ms'] is not None]
    good=[r for r in ok if r['ttft_ms'] is not None and r['ttft_ms']<=ttft_target and (r['tpot_ms'] is None or r['tpot_ms']<=tpot_target)]
    prompt=sum(r.get('prompt_tokens',0) for r in ok);reuse_values=[r.get('reused_tokens') for r in ok if r.get('reused_tokens') is not None];reuse=sum(reuse_values) if reuse_values else None
    return {'requests':len(rows),'successes':len(ok),'failures':len(rows)-len(ok),'elapsed_s':elapsed,'requests_per_s':len(ok)/elapsed,'output_tokens_per_s':sum(r['output_tokens'] for r in ok)/elapsed,'ttft_mean_ms':statistics.fmean(ttft) if ttft else None,'ttft_p50_ms':percentile(ttft,.5),'ttft_p95_ms':percentile(ttft,.95),'ttft_p99_ms':percentile(ttft,.99),'tpot_p50_ms':percentile(tpot,.5),'tpot_p99_ms':percentile(tpot,.99),'queue_p50_ms':percentile([r['queue_ms'] for r in ok if r.get('queue_ms') is not None],.5),'reused_tokens':reuse,'cache_hit_token_ratio':reuse/prompt if prompt and reuse is not None else None,'rejection_rate':sum(r['status'] in (429,'generator_overload') for r in rows)/max(1,len(rows)),'deadline_misses':sum(r['status'] in (504,'timeout','deadline') for r in rows),'interrupted_streams':sum(r['status']=='stream_interrupted' for r in rows),'goodput_requests_per_s':len(good)/elapsed,'goodput_targets_ms':{'ttft':ttft_target,'tpot':tpot_target},'p99_warning':'unstable: fewer than 1000 successful samples' if len(ok)<1000 else None}
def one(a,i,prompt,scheduled=None):
    spec=prompt if isinstance(prompt,dict) else {'messages':[{'role':'user','content':prompt}],'max_tokens':a.max_tokens,'tenant':'bench'}
    prompt=json.dumps(spec['messages'],sort_keys=True) if isinstance(prompt,dict) else prompt
    start=time.perf_counter();first=None;last=None;usage={};metrics={};chunks=0;done=False;status=200;gaps=[];output_hash=hashlib.sha256()
    row={'id':i,'success':False,'status':None,'ttft_ms':None,'tpot_ms':None,'output_tokens':0,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'send_time':start,'scheduling_lag_ms':(start-scheduled)*1000 if scheduled else 0}
    data={'model':a.model,'messages':spec['messages'],'max_tokens':spec['max_tokens'],'stream':True,'temperature':0}
    if a.llama_server:data['stream_options']={'include_usage':True}
    req=urllib.request.Request(a.url+'/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json','X-Timeout-Ms':str(a.timeout_ms),'X-Tenant-ID':spec.get('tenant','bench')})
    try:
        with urllib.request.urlopen(req,timeout=a.timeout_ms/1000+2) as response:
            for line in response:
                if not line.startswith(b'data: '):continue
                raw=line[6:].strip()
                if raw==b'[DONE]':done=True;break
                v=json.loads(raw)
                if 'error' in v:status=v['error'].get('code','error');break
                if v.get('usage'):usage=v['usage']
                if v.get('x_cluster'):metrics=v['x_cluster']
                choices=v.get('choices',[])
                text=choices[0].get('delta',{}).get('content','') if choices else ''
                if text:
                    output_hash.update(text.encode());now=time.perf_counter();chunks+=1
                    if first is None:first=now
                    if last is not None:gaps.append((now-last)*1000)
                    last=now
    except urllib.error.HTTPError as e:status=e.code
    except (TimeoutError,OSError) as e:status='timeout' if 'timed out' in str(e) else type(e).__name__
    except Exception as e:status=type(e).__name__
    end=time.perf_counter();n=usage.get('completion_tokens',chunks)
    if status==200 and not done:status='stream_interrupted'
    row.update(success=done and status==200,status=status,ttft_ms=(first-start)*1000 if first else None,tpot_ms=(last-first)*1000/(n-1) if first and last and n>1 else None,latency_ms=(end-start)*1000,output_tokens=n,prompt_tokens=usage.get('prompt_tokens',0),reused_tokens=metrics['reused_tokens'] if metrics.get('reused_tokens') is not None else (usage.get('prompt_tokens_details') or {}).get('cached_tokens'),reuse_source='gateway' if metrics.get('reused_tokens') is not None else ('llama-server cached_tokens' if (usage.get('prompt_tokens_details') or {}).get('cached_tokens') is not None else None),queue_ms=metrics.get('queue_ms'),token_count_source='usage' if usage else 'content_chunks_estimate',inter_token_gaps_ms=gaps,output_sha256=output_hash.hexdigest())
    return row
def parse_proc_stat(text):
    """utime + stime in clock ticks from the text of /proc/<pid>/stat (all threads of the process)."""
    fields=text.rsplit(')',1)[1].split()
    return int(fields[11])+int(fields[12])
def parse_ps_time(text):
    """BSD/procps ps time: [[dd-]hh:]mm:ss[.ss] -> seconds."""
    t=(text or '').strip()
    if not t:return 0.0
    days,_,rest=t.partition('-') if '-' in t else ('0','',t)
    s=0.0
    for x in rest.split(':'):s=s*60+float(x)
    return int(days)*86400+s
def cpu_seconds(pid=None):
    """User + system CPU seconds of a process so far. Linux: /proc/<pid>/stat; elsewhere getrusage
    for this process and ps (10 ms resolution on macOS) for others. None if the process is gone."""
    own=pid is None or pid==os.getpid();pid=os.getpid() if pid is None else pid
    try:
        with open(f'/proc/{pid}/stat') as f:return parse_proc_stat(f.read())/os.sysconf('SC_CLK_TCK')
    except FileNotFoundError:
        if os.path.exists('/proc/self/stat'):return None
    except (OSError,ValueError,IndexError):return None
    if own:
        r=resource.getrusage(resource.RUSAGE_SELF);return r.ru_utime+r.ru_stime
    t=cmd(['ps','-o','time=','-p',str(pid)])
    return parse_ps_time(t) if t else None
def cpu_method():
    return 'proc_stat' if os.path.exists('/proc/self/stat') else 'getrusage+ps'
def load_prompts(a):
    if a.trace:return [json.loads(l) for l in (ROOT/a.trace).read_text().splitlines() if l.strip()]
    rng=random.Random(a.seed);return [workload(a.workload,i,rng) for i in range(a.requests)]
def client_process(k,a,slots,counter,lock,start_evt,start_wall,ready,done,results):
    """One client process: closed loop over the shared counter with `slots` threads."""
    prompts=load_prompts(a);n=len(prompts);ready.put(k);start_evt.wait()
    t0=time.monotonic();c0=cpu_seconds();rows=[];last_issue=[0.0]
    def loop():
        while True:
            with lock:
                i=counter.value
                if i>=n or (a.duration_s and time.time()-start_wall.value>=a.duration_s):return
                counter.value=i+1;issued=time.time()-start_wall.value;last_issue[0]=max(last_issue[0],issued)
            row=one(a,i,prompts[i]);row['send_offset_s']=issued;row['client_process']=k;rows.append(row)
    threads=[threading.Thread(target=loop) for _ in range(slots)]
    for t in threads:t.start()
    for t in threads:t.join()
    t1=time.monotonic();c1=cpu_seconds()
    done.put(dict(k=k,end=t1))
    results.put(dict(k=k,pid=os.getpid(),threads=slots,rows=rows,cpu_s=None if c0 is None or c1 is None else c1-c0,
                     load_s=t1-t0,last_issue_s=last_issue[0]))
def run_multi(a,state):
    """Coordinator: start a.processes client processes, release them together, measure CPU over the load period."""
    n=len(load_prompts(a));procs_n=max(1,min(a.processes,a.concurrency))
    slots=[a.concurrency//procs_n+(1 if k<a.concurrency%procs_n else 0) for k in range(procs_n)]
    ctx=multiprocessing.get_context('spawn')
    counter=ctx.Value('q',0,lock=False);lock=ctx.Lock();start_evt=ctx.Event();start_wall=ctx.Value('d',0.0,lock=False)
    ready,done,results=ctx.Queue(),ctx.Queue(),ctx.Queue()
    procs=[ctx.Process(target=client_process,args=(k,a,slots[k],counter,lock,start_evt,start_wall,ready,done,results)) for k in range(procs_n)]
    for q in procs:q.start()
    for _ in procs:ready.get(timeout=600)
    watch={}
    for spec in a.cpu_pid:
        name,_,pid=spec.partition('=');watch[name]=int(pid)
    w0={k:cpu_seconds(v) for k,v in watch.items()};c0=cpu_seconds()
    # wall clock: time.monotonic() is not comparable across spawned processes on macOS (~-56 ms seen)
    t0=time.monotonic();start_wall.value=time.time();start_evt.set()
    for _ in procs:done.get()
    t1=time.monotonic();c1=cpu_seconds();w1={k:cpu_seconds(v) for k,v in watch.items()}
    parts=sorted((results.get() for _ in procs),key=lambda r:r['k'])
    for q in procs:q.join()
    load_s=t1-t0;rows=[r for p in parts for r in p['rows']];rows.sort(key=lambda r:r['id'])
    pct=lambda c,s:None if c is None or not s else 100*c/s
    clients=[dict(process=p['k'],pid=p['pid'],threads=p['threads'],requests=len(p['rows']),load_s=p['load_s'],cpu_pct=pct(p['cpu_s'],p['load_s'])) for p in parts]
    coord=pct(None if c0 is None or c1 is None else c1-c0,load_s)
    vals=[c['cpu_pct'] for c in clients]+[coord]
    cpu=dict(method=cpu_method(),window='load period only (release of all client processes to completion of the last request)',
             load_s=load_s,client_processes=clients,coordinator_pct=coord,
             client_max_pct=None if None in vals else max(vals),client_total_pct=None if None in vals else sum(vals),
             monitored={k:pct(None if w0[k] is None or w1[k] is None else w1[k]-w0[k],load_s) for k in watch})
    last_issue=max(p['last_issue_s'] for p in parts)
    duration=dict(target_s=a.duration_s,last_issue_s=last_issue,issued=len(rows),trace_requests=n,
                  trace_exhausted=bool(a.duration_s) and len(rows)>=n and last_issue<a.duration_s)
    return rows,load_s,cpu,duration
def cmd(args):
    try:return subprocess.check_output(args,cwd=ROOT,stderr=subprocess.DEVNULL,text=True).strip()
    except Exception:return None
def main():
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8080');p.add_argument('--model',default='cluster-model');p.add_argument('--requests',type=int,default=60);p.add_argument('--concurrency',type=int,default=4);p.add_argument('--rate',type=float,default=0,help='open-loop requests/sec; zero means closed-loop');p.add_argument('--seed',type=int,default=42);p.add_argument('--workload',choices=['unique','shared','multi-turn','skewed','long-prefill','long-decode','shift','overload'],default='shared');p.add_argument('--max-tokens',type=int,default=16);p.add_argument('--timeout-ms',type=int,default=30000);p.add_argument('--warmup',type=int,default=6);p.add_argument('--output',default='bench/results/run');p.add_argument('--policy',default='prefix-load',help='manifest label; start cluster with matching policy');p.add_argument('--backend',default='fake',help='manifest label');p.add_argument('--llama-server',action='store_true');p.add_argument('--ttft-target-ms',type=float,default=1000);p.add_argument('--tpot-target-ms',type=float,default=100);p.add_argument('--trace',help='JSONL from p1_workloads.make_trace; overrides --workload/--requests');p.add_argument('--arrival',choices=['fixed','poisson','bursty'],default='fixed');p.add_argument('--host-gate',action='store_true',help='record P1 host snapshots and validity');p.add_argument('--host-workers',type=int,default=1);p.add_argument('--state',default='.run/cluster.json',help='process state file for RSS sampling');p.add_argument('--processes',type=int,default=1,help='client processes for the closed loop (multi-process path when > 1)');p.add_argument('--duration-s',type=float,default=0,help='closed loop: keep issuing requests for this many seconds (multi-process path)');p.add_argument('--cpu-pid',action='append',default=[],help='NAME=PID: also measure this process CPU over the load period');a=p.parse_args()
    if not 1<=a.requests<=10000 or not 1<=a.concurrency<=128 or a.rate<0:p.error('invalid load bounds')
    multi=a.processes>1 or a.duration_s>0
    if multi and (a.rate or a.host_gate or not 1<=a.processes<=64 or a.duration_s<0):p.error('--processes/--duration-s: closed loop only (no --rate/--host-gate), 1..64 processes')
    out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True);rng=random.Random(a.seed);prompts=[workload(a.workload,i,rng) for i in range(a.requests)]
    if a.trace:prompts=[json.loads(l) for l in (ROOT/a.trace).read_text().splitlines() if l.strip()];a.requests=len(prompts)
    import sys;sys.path.insert(0,str(ROOT/'bench'));import p1_host,p1_workloads
    due_offsets=p1_workloads.arrivals(len(prompts),a.rate,a.seed,a.arrival) if a.rate else None
    host_before=None
    for i in range(a.warmup):one(a,-1,prompts[i%len(prompts)])
    memory=[];stop=threading.Event();state={}
    try:state=json.loads((ROOT/a.state).read_text())
    except FileNotFoundError:pass
    def sample_memory():
        while not stop.is_set():
            rss=[]
            for proc in (state.get('processes') or [{'pid':x} for x in state.get('pids',[])]):
                value=cmd(['ps','-p',str(proc['pid']),'-o','rss='])
                if value and value.isdigit():rss.append(int(value))
            if rss:memory.append({'time':time.perf_counter(),'rss_kib':sum(rss)})
            stop.wait(.25)
    own_pids=[x['pid'] for x in state.get('processes',[])]+state.get('pids',[])
    if a.host_gate:host_before=p1_host.snapshot(own_pids)
    monitor=threading.Thread(target=sample_memory);monitor.start();start=time.perf_counter();rows=[]
    if multi:
        rows,elapsed,cpu,duration=run_multi(a,state);stop.set();monitor.join();result=summary(rows,elapsed,a.ttft_target_ms,a.tpot_target_ms)
        result.update(cpu=cpu,duration=duration,client_processes=len(cpu['client_processes']))
    else:
      with concurrent.futures.ThreadPoolExecutor(a.concurrency) as pool:
          if not a.rate:rows=list(pool.map(lambda x:one(a,x[0],x[1]),enumerate(prompts)))
          else:
              capacity=threading.BoundedSemaphore(a.concurrency*2);futures=[]
              for i,prompt in enumerate(prompts):
                  due=start+due_offsets[i];time.sleep(max(0,due-time.perf_counter()))
                  if not capacity.acquire(blocking=False):rows.append({'id':i,'success':False,'status':'generator_overload','ttft_ms':None,'tpot_ms':None,'output_tokens':0});continue
                  f=pool.submit(one,a,i,prompt,due);f.add_done_callback(lambda f:capacity.release());futures.append(f)
              rows.extend(f.result() for f in futures)
      elapsed=time.perf_counter()-start;stop.set();monitor.join();rows.sort(key=lambda r:r['id']);result=summary(rows,elapsed,a.ttft_target_ms,a.tpot_target_ms)
    result['peak_process_rss_kib']=max((m['rss_kib'] for m in memory),default=None)
    if a.host_gate:
        pids=[x['pid'] for x in state.get('processes',[])]+state.get('pids',[]);host_after=p1_host.snapshot(pids)
        reasons=p1_host.invalid_reasons(host_before,workers=a.host_workers,servers_running=True)+p1_host.invalid_reasons(host_after,host_before,a.host_workers,servers_running=True)
        result['host_valid']=not reasons;result['host_invalid_reasons']=sorted(set(reasons))
        for h in (host_before,host_after):h.pop('raw',None)
        result['host_snapshots']={'before':host_before,'after':host_after}
    manifest={'schema':1,'config':vars(a),'git_commit':cmd(['git','rev-parse','HEAD']),'source_tree_sha256':source_hash(),'platform':platform.platform(),'machine':platform.machine(),'cpu':cmd(['sysctl','-n','machdep.cpu.brand_string']),'memory_bytes':cmd(['sysctl','-n','hw.memsize']),'python':platform.python_version(),'clang':cmd(['clang++','--version']),'power_state':cmd(['pmset','-g','batt']),'dependencies':json.loads((ROOT/'dependencies.json').read_text()),'cluster':state,'thermal_state':'not measured','build_flags':cmd(['cmake','-LA','-N',state.get('config',{}).get('build','build')]),'warmup':'sequential '+str(a.warmup)+' requests; included in cache state, excluded from timing','created_unix':time.time()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));(out/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(result,indent=2));(out/'memory.json').write_text(json.dumps(memory));print(json.dumps(result,indent=2))
def source_hash():
    h=hashlib.sha256()
    for folder in ['engine','gateway','bench','scripts']:
        for path in sorted((ROOT/folder).rglob('*')):
            if path.is_file() and 'results' not in path.parts and '__pycache__' not in path.parts:h.update(str(path.relative_to(ROOT)).encode()+path.read_bytes())
    return h.hexdigest()
if __name__=='__main__':main()
