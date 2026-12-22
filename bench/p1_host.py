"""Read-only host monitoring. Unknown conditions fail the performance gate."""
import json
import os
import pathlib
import re
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=5)
        return dict(command=args, exit_code=p.returncode, stdout=p.stdout, stderr=p.stderr)
    except (OSError, subprocess.TimeoutExpired) as e:
        return dict(command=args, exit_code=None, stdout='', stderr=str(e))


def parse_vm(text):
    page = re.search(r'page size of (\d+) bytes', text)
    values = {k.strip(): int(v) for k, v in re.findall(r'^([^:\n]+):\s+(\d+)\.', text, re.M)}
    if not page:
        return {}
    size = int(page.group(1))
    return dict(page_size=size, available_estimate_bytes=size*(values.get('Pages free',0)+values.get('Pages inactive',0)),
                swapouts=values.get('Swapouts'), pageouts=values.get('Pageouts'), counters=values)


def snapshot(pids=()):
    raw = {name:command(args) for name,args in {
        'power':['pmset','-g','batt'], 'thermal':[str(ROOT/'build/host-thermal')],
        'vm':['vm_stat'], 'swap':['sysctl','vm.swapusage'],
        'pressure':['sysctl','-n','kern.memorystatus_vm_pressure_level'],
        'processes':['ps','-axo','pid,pcpu,rss,comm'],
    }.items()}
    swap = re.search(r'used\s*=\s*([\d.]+)M',raw['swap']['stdout'])
    processes=[]
    for line in raw['processes']['stdout'].splitlines()[1:]:
        parts=line.split(None,3)
        if len(parts)==4:
            try: processes.append(dict(pid=int(parts[0]),cpu_pct=float(parts[1]),rss_kib=int(parts[2]),command=parts[3]))
            except ValueError: pass
    owned=set(pids)|{os.getpid(),os.getppid()}
    background=[p for p in processes if p['pid'] not in owned]
    def integer(name):
        try:return int(raw[name]['stdout'].strip()) if raw[name]['exit_code']==0 else None
        except ValueError:return None
    return dict(unix=time.time(),ac_power=("'AC Power'" in raw['power']['stdout']) if raw['power']['exit_code']==0 else None,
                thermal_state=integer('thermal'),pressure_level=integer('pressure'),
                swap_used_mib=float(swap.group(1)) if swap else None,vm=parse_vm(raw['vm']['stdout']),
                background_cpu_max=max((p['cpu_pct'] for p in background),default=None),
                background_cpu_sum=sum(p['cpu_pct'] for p in background),
                top_background=sorted(background,key=lambda p:p['cpu_pct'],reverse=True)[:10],
                owned_rss_kib=sum(p['rss_kib'] for p in processes if p['pid'] in set(pids)),raw=raw)


def invalid_reasons(sample, baseline=None, workers=1, servers_running=False):
    reasons=[]
    if sample.get('ac_power') is not True: reasons.append('AC power absent or unknown')
    if sample.get('thermal_state') != 0: reasons.append('thermal state not confirmed nominal')
    if sample.get('pressure_level') != 1: reasons.append('memory pressure not confirmed normal')
    swap=sample.get('swap_used_mib')
    # Amended 2026-12-21 before any P1 timing data (user decision): absolute swap is
    # recorded, not gated; swap growth >64 MiB and swapouts during a run invalidate it.
    if swap is None: reasons.append('swap usage unknown')
    available=sample.get('vm',{}).get('available_estimate_bytes')
    # Three-worker budget lowered 6->4 GiB on 2026-12-21 (user decision) from measured
    # footprint: peak 2.29 GiB (3 workers+gateway), 1.77 GiB (3 upstream), zero swap growth.
    # The free-memory budget is a pre-start admission check; once servers are loaded,
    # memory pressure, swap growth and swapouts detect excursions instead.
    if not servers_running and (available is None or available<(3 if workers==1 else 4)*1024**3):
        reasons.append('insufficient free+inactive memory estimate')
    if sample.get('background_cpu_max') is None or sample['background_cpu_max']>25 or sample.get('background_cpu_sum',0)>100:
        reasons.append('background CPU exceeds declared threshold or is unknown')
    if baseline:
        old=baseline.get('swap_used_mib')
        if swap is not None and old is not None and swap>old+64: reasons.append('swap grew over 64 MiB')
        a=baseline.get('vm',{}).get('swapouts');b=sample.get('vm',{}).get('swapouts')
        if a is not None and b is not None and b>a: reasons.append('swapouts occurred during run')
    return reasons


if __name__=='__main__':
    result=snapshot(); result['invalid_reasons']=invalid_reasons(result)
    print(json.dumps(result,indent=2))
    raise SystemExit(3 if result['invalid_reasons'] else 0)
