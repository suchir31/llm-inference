#!/usr/bin/env python3
"""Two alternating matched CPU runs: our one-worker gateway vs pinned llama-server."""
import json,pathlib,subprocess,sys,time,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
def execute(args):subprocess.run(args,cwd=ROOT,check=True)
for repeat in range(2):
 for target in (['gateway','llama-server'] if repeat==0 else ['llama-server','gateway']):
  proc=None
  try:
   if target=='gateway':execute([sys.executable,'scripts/cluster.py','start','--build','build-real','--backend','llama','--workers','1'])
   else:
    args=[str(ROOT/'build-baseline/bin/llama-server'),'-m',str(ROOT/'models/model.gguf'),'--host','127.0.0.1','--port','8080','--alias','cluster-model','-np','8','-c','24576','--kv-unified-per-slot','2048','-b','128','-ub','128','-t','4','-tb','4','-ngl','0','--cache-ram','0','--no-context-shift','--kv-unified']
    f=(ROOT/'bench/results/llama-server.log').open('w');proc=subprocess.Popen(args,cwd=ROOT,stdout=f,stderr=f)
    for _ in range(300):
     try:
      with urllib.request.urlopen('http://127.0.0.1:8080/health',timeout=1) as r:
       if r.status==200:break
     except Exception:time.sleep(.1)
    else:raise RuntimeError('llama-server startup failed')
   output='bench/results/comparison-'+target+'-r'+str(repeat)
   command=[sys.executable,'bench/run.py','--backend','llama','--requests','24','--output',output]
   if target=='llama-server':command+=['--llama-server']
   execute(command)
   if target=='llama-server':
    path=ROOT/output/'manifest.json';manifest=json.loads(path.read_text());manifest['baseline_argv']=args;manifest['baseline_build_flags']=subprocess.check_output(['cmake','-LA','-N','build-baseline'],cwd=ROOT,text=True);path.write_text(json.dumps(manifest,indent=2))
  finally:
   if proc:proc.terminate();proc.wait(timeout=20);f.close()
   else:execute([sys.executable,'scripts/cluster.py','stop'])
