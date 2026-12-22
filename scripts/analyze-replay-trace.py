#!/usr/bin/env python3
"""Compare tensor traces by name, operation and occurrence, never by name alone."""
import argparse
import collections
import json
import math
import pathlib


def keyed(rows):
    counts = collections.Counter()
    result = {}
    for row in rows:
        base = (row['name'], row['op'])
        key = (*base, counts[base])
        counts[base] += 1
        result[key] = row
    return result


def compare(a, b):
    right = keyed(b)
    result = []
    for key, x in keyed(a).items():
        y = right.get(key)
        row = dict(name=key[0], op=key[1], occurrence=key[2], reference_shape=x['shape'])
        if y is None:
            row['status'] = 'unmatched'
        elif x['shape'] != y['shape']:
            row.update(status='different_layout', candidate_shape=y['shape'])
        elif any(v is None or not math.isfinite(v) for v in x['values'] + y['values']):
            row['status'] = 'nonfinite_or_masked'
        else:
            if len(x['values']) != len(y['values']) or not x['values']:
                raise ValueError('invalid tensor value count')
            errors = [abs(v-w) for v, w in zip(x['values'], y['values'])]
            row.update(status='compared', max_abs=max(errors), mean_abs=sum(errors)/len(errors))
        # build_inp_embd constructs an unused mixed-input branch for token-only input.
        # Its callback storage is not evidence about the selected token embedding path.
        row['unused_mixed_embedding_branch'] = key[0] in ('node_1', 'node_2', ' (view)')
        result.append(row)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference'); p.add_argument('candidate'); p.add_argument('output')
    a = p.parse_args()
    read = lambda path: [json.loads(s) for s in pathlib.Path(path).read_text().splitlines()]
    rows = compare(read(a.reference), read(a.candidate))
    pathlib.Path(a.output).write_text(json.dumps(rows, indent=2)+'\n')
    active = [r for r in rows if not r['unused_mixed_embedding_branch'] and r.get('status') == 'compared']
    for threshold in (0, 1e-3):
        print(json.dumps({'threshold': threshold, 'first_above': next((r for r in active if r['max_abs'] > threshold), None)}))
