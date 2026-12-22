#!/usr/bin/env python3
"""P1 tokenizer/template audit: worker rendering vs llama-server Jinja rendering.

Renders each trace request the way the worker does (ChatML via the C template API,
SmolLM default system prompt injected when absent), compares it with llama-server
/apply-template, tokenizes both via /tokenize, and optionally compares usage
prompt_tokens reported by the gateway and by llama-server for one-token requests.
"""
import argparse, json, sys, urllib.request
SYSTEM = 'You are a helpful AI assistant named SmolLM, trained by Hugging Face'

def post(url, body, headers=None):
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json', **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r: return json.loads(r.read())

def worker_render(messages):
    m = messages if messages and messages[0]['role'] == 'system' else [dict(role='system', content=SYSTEM)] + messages
    return ''.join(f"<|im_start|>{x['role']}\n{x['content']}<|im_end|>\n" for x in m) + '<|im_start|>assistant\n'

def usage(url, row, tenant):
    body = dict(model='cluster-model', messages=row['messages'], max_tokens=1, temperature=0, stream=False)
    return post(url+'/v1/chat/completions', body, {'X-Tenant-ID': tenant})['usage']['prompt_tokens']

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('trace'); p.add_argument('--upstream', default='http://127.0.0.1:9101')
    p.add_argument('--gateway'); p.add_argument('--output')
    a = p.parse_args(); rows = [json.loads(l) for l in open(a.trace) if l.strip()]; results = []
    for i, row in enumerate(rows):
        jinja = post(a.upstream+'/apply-template', dict(messages=row['messages']))['prompt']
        ours = worker_render(row['messages'])
        tj = post(a.upstream+'/tokenize', dict(content=jinja, add_special=True, parse_special=True))['tokens']
        to = post(a.upstream+'/tokenize', dict(content=ours, add_special=True, parse_special=True))['tokens']
        r = dict(id=row['id'], prompt_sha256=row['prompt_sha256'], render_equal=jinja == ours, tokens_equal=tj == to, n_tokens=len(to))
        if a.gateway:
            r['gateway_prompt_tokens'] = usage(a.gateway, row, f'audit-{i}')  # unique tenant: no cross-request cache
            r['upstream_prompt_tokens'] = usage(a.upstream, row, 'audit')
            r['usage_equal'] = r['gateway_prompt_tokens'] == r['upstream_prompt_tokens'] == len(to)
        results.append(r)
    keys = [k for k in ('render_equal', 'tokens_equal', 'usage_equal') if k in results[0]]
    summary = dict(requests=len(results), **{k: sum(r[k] for r in results) for k in keys}, results=results)
    if a.output: open(a.output, 'w').write(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'results'}))
    sys.exit(0 if all(summary[k] == len(results) for k in keys) else 1)
