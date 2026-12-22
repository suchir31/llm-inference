#!/usr/bin/env python3
"""Check logical layer-0 KV equality in the original 189-token replay trace.

The mapping follows seq_cp/seq_rm and lowest-free-slot allocation in the pinned
unified cache. This mapping is specific to replay_repro's original case.
"""
import json
import math
import pathlib
import sys

directory = pathlib.Path(sys.argv[1])
cold = [json.loads(s) for s in (directory/'tensor-cold.jsonl').read_text().splitlines()]
replay = [json.loads(s) for s in (directory/'tensor-replay.jsonl').read_text().splitlines()]


def tensor(rows, name, op):
    return next(r['values'] for r in rows if r['name']==name and r['op']==op)


q, qr = (tensor(rows,'Qcur-0','ROPE') for rows in (cold,replay))
k, kr = (tensor(rows,'cache_k_l0 (view)','VIEW') for rows in (cold,replay))
v, vr = (tensor(rows,'cache_v_l0 (view)','VIEW') for rows in (cold,replay))
assert len(q)==576 and len(k)==256*192 and len(kr)==512*192
physical = list(range(94))+list(range(189,283))+[94]
key_error = max(abs(k[pos*192+j]-kr[physical[pos]*192+j]) for pos in range(189) for j in range(192))
value_error = max(abs(v[pos*192+j]-vr[physical[pos]*192+j]) for pos in range(189) for j in range(192))
reference = []
for head in range(9):
    scores = [sum(q[head*64+j]*k[pos*192+(head//3)*64+j] for j in range(64))/8 for pos in range(189)]
    maximum = max(scores)
    weights = [math.exp(s-maximum) for s in scores]
    total = sum(weights)
    reference.extend(sum(weights[pos]*v[pos*192+(head//3)*64+j] for pos in range(189))/total for j in range(64))
attention, attention_replay = (tensor(rows,'node_24','FLASH_ATTN_EXT') for rows in (cold,replay))
result = dict(mapping='logical 0..93 -> physical 0..93; 94..187 -> 189..282; 188 -> 94',
    logical_tokens=189,cold_padded_rows=256,replay_padded_rows=512,
    q_max_abs=max(abs(x-y) for x,y in zip(q,qr)),mapped_k_max_abs=key_error,mapped_v_max_abs=value_error,
    attention_max_abs=max(abs(x-y) for x,y in zip(attention,attention_replay)),
    cold_vs_float64_attention_max_abs=max(abs(x-y) for x,y in zip(attention,reference)),
    replay_vs_float64_attention_max_abs=max(abs(x-y) for x,y in zip(attention_replay,reference)))
(directory/'logical-kv-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
