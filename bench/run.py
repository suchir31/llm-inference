#!/usr/bin/env python3
"""Bounded open/closed-loop SSE load generator. Only stdlib dependencies."""
import argparse,concurrent.futures,hashlib,json,math,os,pathlib,platform,random,statistics,subprocess,threading,time,urllib.error,urllib.request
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
    return {'requests':len(rows),'successes':len(ok),'failures':len(rows)-len(ok),'elapsed_s':elapsed,'requests_per_s':len(ok)/elapsed,'output_tokens_per_s':sum(r['output_tokens'] for r in ok)/elapsed,'ttft_p50_ms':percentile(ttft,.5),'ttft_p99_ms':percentile(ttft,.99),'tpot_p50_ms':percentile(tpot,.5),'tpot_p99_ms':percentile(tpot,.99),'queue_p50_ms':percentile([r['queue_ms'] for r in ok if r.get('queue_ms') is not None],.5),'reused_tokens':reuse,'cache_hit_token_ratio':reuse/prompt if prompt and reuse is not None else None,'rejection_rate':sum(r['status'] in (429,'generator_overload') for r in rows)/max(1,len(rows)),'deadline_misses':sum(r['status'] in (504,'timeout','deadline') for r in rows),'interrupted_streams':sum(r['status']=='stream_interrupted' for r in rows),'goodput_requests_per_s':len(good)/elapsed,'goodput_targets_ms':{'ttft':ttft_target,'tpot':tpot_target},'p99_warning':'unstable: fewer than 1000 successful samples' if len(ok)<1000 else None}
def one(a,i,prompt,scheduled=None):
    start=time.perf_counter();first=None;last=None;usage={};metrics={};chunks=0;done=False;status=200;gaps=[];output_hash=hashlib.sha256()
    row={'id':i,'success':False,'status':None,'ttft_ms':None,'tpot_ms':None,'output_tokens':0,'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest(),'send_time':start,'scheduling_lag_ms':(start-scheduled)*1000 if scheduled else 0}
    data={'model':a.model,'messages':[{'role':'user','content':prompt}],'max_tokens':a.max_tokens,'stream':True,'temperature':0}
    if a.llama_server:data['stream_options']={'include_usage':True}
    req=urllib.request.Request(a.url+'/v1/chat/completions',json.dumps(data).encode(),{'Content-Type':'application/json','X-Timeout-Ms':str(a.timeout_ms),'X-Tenant-ID':'bench'})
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
    row.update(success=done and status==200,status=status,ttft_ms=(first-start)*1000 if first else None,tpot_ms=(last-first)*1000/(n-1) if first and last and n>1 else None,latency_ms=(end-start)*1000,output_tokens=n,prompt_tokens=usage.get('prompt_tokens',0),reused_tokens=metrics.get('reused_tokens'),queue_ms=metrics.get('queue_ms'),token_count_source='usage' if usage else 'content_chunks_estimate',inter_token_gaps_ms=gaps,output_sha256=output_hash.hexdigest())
    return row
def cmd(args):
    try:return subprocess.check_output(args,cwd=ROOT,stderr=subprocess.DEVNULL,text=True).strip()
    except Exception:return None
def main():
    p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8080');p.add_argument('--model',default='cluster-model');p.add_argument('--requests',type=int,default=60);p.add_argument('--concurrency',type=int,default=4);p.add_argument('--rate',type=float,default=0,help='open-loop requests/sec; zero means closed-loop');p.add_argument('--seed',type=int,default=42);p.add_argument('--workload',choices=['unique','shared','multi-turn','skewed','long-prefill','long-decode','shift','overload'],default='shared');p.add_argument('--max-tokens',type=int,default=16);p.add_argument('--timeout-ms',type=int,default=30000);p.add_argument('--warmup',type=int,default=6);p.add_argument('--output',default='bench/results/run');p.add_argument('--policy',default='prefix-load',help='manifest label; start cluster with matching policy');p.add_argument('--backend',default='fake',help='manifest label');p.add_argument('--llama-server',action='store_true');p.add_argument('--ttft-target-ms',type=float,default=1000);p.add_argument('--tpot-target-ms',type=float,default=100);a=p.parse_args()
    if not 1<=a.requests<=10000 or not 1<=a.concurrency<=128 or a.rate<0:p.error('invalid load bounds')
    out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True);rng=random.Random(a.seed);prompts=[workload(a.workload,i,rng) for i in range(a.requests)]
    for i in range(a.warmup):one(a,-1,prompts[i%len(prompts)])
    memory=[];stop=threading.Event();state={}
    try:state=json.loads((ROOT/'.run/cluster.json').read_text())
    except FileNotFoundError:pass
    def sample_memory():
        while not stop.is_set():
            rss=[]
            for proc in state.get('processes',[]):
                value=cmd(['ps','-p',str(proc['pid']),'-o','rss='])
                if value and value.isdigit():rss.append(int(value))
            if rss:memory.append({'time':time.perf_counter(),'rss_kib':sum(rss)})
            stop.wait(.25)
    monitor=threading.Thread(target=sample_memory);monitor.start();start=time.perf_counter();rows=[]
    with concurrent.futures.ThreadPoolExecutor(a.concurrency) as pool:
        if not a.rate:rows=list(pool.map(lambda x:one(a,x[0],x[1]),enumerate(prompts)))
        else:
            capacity=threading.BoundedSemaphore(a.concurrency*2);futures=[]
            for i,prompt in enumerate(prompts):
                due=start+i/a.rate;time.sleep(max(0,due-time.perf_counter()))
                if not capacity.acquire(blocking=False):rows.append({'id':i,'success':False,'status':'generator_overload','ttft_ms':None,'tpot_ms':None,'output_tokens':0});continue
                f=pool.submit(one,a,i,prompt,due);f.add_done_callback(lambda f:capacity.release());futures.append(f)
            rows.extend(f.result() for f in futures)
    elapsed=time.perf_counter()-start;stop.set();monitor.join();rows.sort(key=lambda r:r['id']);result=summary(rows,elapsed,a.ttft_target_ms,a.tpot_target_ms)
    result['peak_process_rss_kib']=max((m['rss_kib'] for m in memory),default=None)
    manifest={'schema':1,'config':vars(a),'git_commit':cmd(['git','rev-parse','HEAD']),'source_tree_sha256':source_hash(),'platform':platform.platform(),'machine':platform.machine(),'cpu':cmd(['sysctl','-n','machdep.cpu.brand_string']),'memory_bytes':cmd(['sysctl','-n','hw.memsize']),'python':platform.python_version(),'clang':cmd(['clang++','--version']),'power_state':cmd(['pmset','-g','batt']),'dependencies':json.loads((ROOT/'dependencies.json').read_text()),'cluster':state,'thermal_state':'not measured','build_flags':cmd(['cmake','-LA','-N',state.get('config',{}).get('build','build')]),'warmup':'sequential '+str(a.warmup)+' requests; included in cache state, excluded from timing','created_unix':time.time()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));(out/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows));(out/'summary.json').write_text(json.dumps(result,indent=2));(out/'memory.json').write_text(json.dumps(memory));print(json.dumps(result,indent=2))
def source_hash():
    h=hashlib.sha256()
    for folder in ['engine','gateway','bench','scripts']:
        for path in sorted((ROOT/folder).rglob('*')):
            if path.is_file() and 'results' not in path.parts and '__pycache__' not in path.parts:h.update(str(path.relative_to(ROOT)).encode()+path.read_bytes())
    return h.hexdigest()
if __name__=='__main__':main()
