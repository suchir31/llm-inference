#!/usr/bin/env python3
"""Summarize P1 runs: valid-host runs only, latest record per cell name.

Per cell configuration: number of valid repetitions, median across runs and a
run-level percentile-bootstrap 95% interval (runs are the resampling unit, not
requests or tokens). Writes artifacts/phase2-p1/summary.{md,json}.
"""
import json, pathlib, random, statistics

ROOT = pathlib.Path(__file__).resolve().parents[1]
import os
BASE = ROOT/os.environ.get('P1_RUNS', 'artifacts/phase2-p1/runs')
OUTDIR = BASE.parent
METRICS = ['ttft_p50_ms', 'ttft_p99_ms', 'tpot_p50_ms', 'output_tokens_per_s', 'goodput_requests_per_s']
KEYS = ['target', 'cache', 'overlap', 'concurrency', 'rate', 'arrival', 'length', 'popularity', 'kind']


def boot(values, n=2000, seed=1):
    if len(values) < 2: return None
    rng = random.Random(seed)
    meds = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(n))
    return [meds[int(.025*n)], meds[int(.975*n)-1]]


def stage_summary(stage):
    path = BASE/stage/'cells.jsonl'
    if not path.exists(): return None
    latest = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line); latest[r['name']] = r
    groups, counts = {}, dict(planned=len(latest), valid=0, invalid=0, skipped=0, failed_requests=0)
    for r in latest.values():
        if r['status'] != 'ok': counts['skipped'] += 1; continue
        if not r.get('host_valid'): counts['invalid'] += 1; continue
        counts['valid'] += 1; s = r['summary']; counts['failed_requests'] += s.get('failures') or 0
        groups.setdefault(tuple(r['cell'][k] for k in KEYS), []).append(s)
    rows = []
    for key, runs in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
        row = dict(zip(KEYS, key), valid_runs=len(runs), requests=sum(s['requests'] for s in runs),
                   successes=sum(s['successes'] for s in runs))
        for m in METRICS:
            vals = [s[m] for s in runs if s.get(m) is not None]
            row[m] = statistics.median(vals) if vals else None; row[m+'_ci95'] = boot(vals)
        rows.append(row)
    return dict(counts=counts, rows=rows)


def fmt(v, ci=None, d=1):
    if v is None: return 'n/a'
    s = f'{v:.{d}f}'
    return s + (f' [{ci[0]:.{d}f}–{ci[1]:.{d}f}]' if ci else '')


if __name__ == '__main__':
    out = {s: stage_summary(s) for s in ('pilot', 'primary', 'crossover', 'load', 'workloads')}
    out = {k: v for k, v in out.items() if v}
    (OUTDIR/'summary.json').write_text(json.dumps(out, indent=2))
    md = ['# P1 summary (valid-host runs only; median across runs, run-level bootstrap 95% CI)\n',
          'Pilot is one repetition and unstable. Fewer than five valid runs in a cell is labeled.\n']
    for stage, data in out.items():
        c = data['counts']
        md += [f'\n## {stage}\n', f"cells {c['planned']}: valid {c['valid']}, invalid {c['invalid']}, skipped {c['skipped']}; failed requests in valid runs {c['failed_requests']}\n",
               '| target | cache | overlap | conc | rate | variant | runs | ok/req | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | out tok/s | goodput req/s |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for r in data['rows']:
            variant = '/'.join(str(r[k]) for k in ('arrival', 'length', 'popularity', 'kind'))
            md.append(f"| {r['target']} | {r['cache']} | {r['overlap']} | {r['concurrency']} | {r['rate']} | {variant} | "
                      f"{r['valid_runs']}{'' if r['valid_runs'] >= 5 or stage == 'pilot' else ' ⚠'} | {r['successes']}/{r['requests']} | "
                      + ' | '.join(fmt(r[m], r[m+'_ci95'], 2 if m == 'tpot_p50_ms' else 1) for m in METRICS) + ' |')
    (OUTDIR/'summary.md').write_text('\n'.join(md)+'\n')
    print('\n'.join(md[:3])); print({k: v['counts'] for k, v in out.items()})
