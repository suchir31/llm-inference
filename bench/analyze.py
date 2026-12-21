#!/usr/bin/env python3
import argparse,json,pathlib,statistics
p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');a=p.parse_args();groups={}
for pattern in a.runs:
    for f in pathlib.Path(pattern).rglob('summary.json'):
        if 'exploratory-template-mismatch' in f.parts:continue
        s=json.loads(f.read_text());m=json.loads((f.parent/'manifest.json').read_text());c=m['config'];cluster=m.get('cluster',{}).get('config',{});key=(c['backend'],c['policy'],c['workload'],cluster.get('workers'),cluster.get('slots'),cluster.get('cache'))
        groups.setdefault(key,[]).append(s)
for key,runs in groups.items():
    print(key,'runs=',len(runs))
    for metric in ['requests_per_s','output_tokens_per_s','ttft_p50_ms','ttft_p99_ms','tpot_p50_ms','cache_hit_token_ratio','goodput_requests_per_s']:
        xs=[r[metric] for r in runs if r[metric] is not None]
        if xs:print(' ',metric,'mean=',round(statistics.mean(xs),3),'stdev=',round(statistics.stdev(xs),3) if len(xs)>1 else 'n/a')
