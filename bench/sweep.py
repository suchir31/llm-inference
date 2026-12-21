#!/usr/bin/env python3
"""Alternates policy order. Restarts clear cache state between experiments."""
import argparse,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--backend',default='fake',choices=['fake','llama','reference']);p.add_argument('--build',default='build');p.add_argument('--repeats',type=int,default=2);p.add_argument('--requests',type=int,default=40);p.add_argument('--suite',choices=['routing','engine','workloads'],default='routing');a=p.parse_args()
if a.suite=='routing':cases=[(policy,3,8,'on','shared',0) for policy in ['round-robin','least-loaded','prefix-only','prefix-load']]
elif a.suite=='engine':cases=[('prefix-load',1,slots,cache,'shared',0) for slots,cache in [(1,'off'),(8,'off'),(8,'on')]]
else:cases=[('prefix-load',3,8,'on',w,50 if w=='overload' else 0) for w in ['unique','multi-turn','skewed','long-prefill','long-decode','shift','overload']]
for repeat in range(a.repeats):
    for policy,workers,slots,cache,workload,rate in (cases if repeat%2==0 else list(reversed(cases))):
        name=f'{a.backend}-{a.suite}-{policy}-s{slots}-{cache}-{workload}-r{repeat}'
        try:
            subprocess.run([sys.executable,'scripts/cluster.py','start','--build',a.build,'--backend',a.backend,'--workers',str(workers),'--slots',str(slots),'--cache',cache,'--policy',policy],cwd=ROOT,check=True)
            subprocess.run([sys.executable,'bench/run.py','--backend',a.backend,'--policy',policy,'--workload',workload,'--rate',str(rate),'--requests',str(a.requests),'--concurrency','4','--output','bench/results/'+name],cwd=ROOT,check=True)
        finally:subprocess.run([sys.executable,'scripts/cluster.py','stop'],cwd=ROOT,check=True)
