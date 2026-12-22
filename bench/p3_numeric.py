"""P3: per-scenario numerical summary of a serving_validation results.jsonl.
Usage: python3 bench/p3_numeric.py RESULTS.jsonl [SCENARIO ...]"""
import json, sys
from collections import defaultdict

def summarize(path):
    steps = defaultdict(list); comps = defaultdict(list); summary = config = None
    for line in open(path):
        r = json.loads(line)
        t = r['type']
        if t == 'generation_step' and r['equal_input_history']: steps[r['scenario']].append(r['metrics'])
        elif t == 'comparison': comps[r['scenario']].append(r)
        elif t == 'summary': summary = r
        elif t == 'config': config = r
    out = {}
    for sc, cs in comps.items():
        ms = steps[sc]
        out[sc] = dict(
            comparisons=len(cs),
            strict_failures=sum(not c['strict_pass'] for c in cs),
            max_abs=max(c['max_abs_equal_history'] for c in cs),
            trajectory_changes=sum(not c['multi_token_exact'] for c in cs),
            divergent=[(c['fixture'], c['first_divergent_position']) for c in cs if not c['multi_token_exact']],
            equal_history_steps=len(ms),
            next_token_flips=sum(not m['next_token_equal'] for m in ms),
            min_top5_overlap=min((m['top5_overlap'] for m in ms), default=None),
            max_margin_delta=max((abs(m['reference_margin'] - m['candidate_margin']) for m in ms), default=None),
        )
    return dict(config=config, summary=summary, scenarios=out)

if __name__ == '__main__':
    s = summarize(sys.argv[1]); want = sys.argv[2:]
    print(json.dumps(s['summary'])); print(json.dumps(s['config']))
    for sc, v in s['scenarios'].items():
        if not want or sc in want: print(sc, json.dumps(v))
