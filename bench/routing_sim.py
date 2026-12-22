#!/usr/bin/env python3
"""Prefix-hit simulation for the redesigned routing workloads (plan only, 2026-12-22).

Closed loop: W workers x c requests in flight per worker; equal service times, so the
oldest in-flight request finishes next and a new request arrives. Groups follow a Zipf
distribution. A request "hits" if its group's prefix is reusable on the chosen worker.

Ours: each worker keeps R retained prompts (LRU; independent of active sequences, as in
LlamaBackend::retain). Routing: round-robin (cyclic), least-loaded (fewest in flight),
prefix-only (worker holding the prefix, else least-loaded), prefix-load (holding worker
unless it has >= 2 more in flight than the least loaded).
llama-server: each server has 8 slots that each keep their last prompt; a new request can
reuse only an idle slot whose last prompt shares the prefix, else takes the LRU idle slot.
Dispatcher: round-robin or least-loaded (no prefix-aware dispatch exists for upstream).
Simplifications: no queueing-time model, retain happens at dispatch, one prefix per group.
"""
import random, sys
from collections import deque


def zipf_groups(n_groups, s, n, seed):
    rng = random.Random(seed); w = [1/(j+1)**s for j in range(n_groups)]
    return rng.choices(range(n_groups), weights=w, k=n)


def sim_ours(G, W, c, R, policy, keys=None, rate=None, prefix=1000, prompt=1100, penalty=5.0):
    """keys: cache key per request (default group; (tenant, group) models per-tenant namespaces).
    rate: if given, prefix-load uses the router's cost uncached/rate + min(1000, load*penalty)."""
    K = keys or G
    retained = [deque() for _ in range(W)]; inflight = [0]*W; fifo = deque(); hits = 0; rr = 0
    def place(g):
        nonlocal rr
        if policy == 'round-robin': k = rr % W; rr += 1
        else:
            least = min(range(W), key=lambda j: inflight[j])
            holders = [j for j in range(W) if g in retained[j]]
            if policy == 'least-loaded' or not holders: k = least
            else:
                k = min(holders, key=lambda j: inflight[j])
                if policy == 'prefix-load' and rate is not None:
                    cost = lambda j: (prompt - (prefix if g in retained[j] else 0))/rate + min(1000, inflight[j]*penalty)
                    k = min(range(W), key=cost)
                elif policy == 'prefix-load' and inflight[k] >= inflight[least] + 2: k = least
        return k
    for i, g in enumerate(K):
        if len(fifo) >= W*c:
            inflight[fifo.popleft()] -= 1
        k = place(g); hit = g in retained[k]; hits += hit and i >= len(G)//10
        if hit: retained[k].remove(g)
        retained[k].append(g)
        if len(retained[k]) > R: retained[k].popleft()
        inflight[k] += 1; fifo.append(k)
    return hits/(len(G)-len(G)//10)


def sim_upstream(G, W, c, policy, slots=8, ram=0):
    """ram: prompts held by llama-server's RAM prompt cache (--cache-ram; default 8192 MiB).
    On launch the slot's outgoing prompt is saved (LRU, cache_idle_slots also saves idle ones)
    and the best saved prompt is restored; a same-group prompt keeps ~88% > 25% threshold."""
    cache = [deque() for _ in range(W)]
    servers = [[dict(group=None, busy=False, used=0) for _ in range(slots)] for _ in range(W)]
    inflight = [0]*W; fifo = deque(); hits = 0; rr = 0; t = 0
    for i, g in enumerate(G):
        t += 1
        if len(fifo) >= W*c:
            k0, s0 = fifo.popleft(); servers[k0][s0]['busy'] = False; inflight[k0] -= 1
        if policy == 'round-robin': k = rr % W; rr += 1
        else: k = min(range(W), key=lambda j: inflight[j])
        idle = [s for s in range(slots) if not servers[k][s]['busy']]
        if not idle:  # server full: request waits for its oldest slot (no reuse decision possible now)
            idle = [min(range(slots), key=lambda s: servers[k][s]['used'])]
        match = [s for s in idle if servers[k][s]['group'] == g]
        s = match[0] if match else min(idle, key=lambda s: servers[k][s]['used'])
        hit = bool(match)
        if ram:
            old = servers[k][s]['group']
            if old is not None and not match:
                if old in cache[k]: cache[k].remove(old)
                cache[k].append(old)
                while len(cache[k]) > ram: cache[k].popleft()
            hit = hit or g in cache[k]
            if g in cache[k]: cache[k].remove(g); cache[k].append(g)  # LRU touch on restore
        hits += hit and i >= len(G)//10
        servers[k][s].update(group=g, busy=True, used=t); inflight[k] += 1; fifo.append((k, s))
    return hits/(len(G)-len(G)//10)


def table(name, n_groups, skew, seed=11, n=20000):
    G = zipf_groups(n_groups, skew, n, seed)
    print(f'\n### {name}: {n_groups} groups, Zipf s={skew}\n')
    print('| workers | req/worker | ours RR (R=4/8) | ours least-loaded (4/8) | ours prefix-only (4/8) | ours prefix-load (4/8) | llama-server RR | llama-server least-loaded |')
    print('|---|---|---|---|---|---|---|---|')
    for W in (1, 2, 4):
        for c in (4, 8):
            cells = [f"{sim_ours(G, W, c, 4, p):.0%} / {sim_ours(G, W, c, 8, p):.0%}"
                     for p in ('round-robin', 'least-loaded', 'prefix-only', 'prefix-load')]
            up = [f"{sim_upstream(G, W, c, p):.0%}" for p in ('round-robin', 'least-loaded')]
            print(f"| {W} | {c} | " + ' | '.join(cells + up) + ' |')


def table_r4(seed=11, n=20000, groups=24, skew=1.2, tenants=16):
    """R = 4 (R = 8 not accepted). Case B as designed. Two tenant mappings for ours:
    tenant = group (one namespace per group) and tenant = request id mod 16 (as first planned;
    our cache namespace is per tenant, llama-server's is not)."""
    G = zipf_groups(groups, skew, n, seed)
    mappings = {'tenant = group': None, 'tenant = id mod 16': [(i % tenants, g) for i, g in enumerate(G)]}
    print(f'\n### Case B at R = 4: {groups} groups, Zipf s={skew}; 4 workers x 4 retained = 16 prompts < {groups} groups\n')
    print('| tenants | workers | req/worker | RR | least-loaded | prefix-only | prefix-load (2 tok/ms) | prefix-load (20 tok/ms) | PL - RR (2 tok/ms) | llama-server RR | llama-server LL |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    print('(llama-server columns: --cache-ram 0, idle-slot reuse only, as in all runs so far)')
    gate = []
    for mname, keys in mappings.items():
        for W in (1, 2, 4):
            for c in (4, 8):
                rr, ll, po = (sim_ours(G, W, c, 4, p, keys) for p in ('round-robin', 'least-loaded', 'prefix-only'))
                pl2, pl20 = (sim_ours(G, W, c, 4, 'prefix-load', keys, rate=r) for r in (2, 20))
                up = [sim_upstream(G, W, c, p) for p in ('round-robin', 'least-loaded')]
                d = pl2 - rr
                if W > 1: gate.append((mname, W, c, d))
                print(f'| {mname} | {W} | {c} | {rr:.0%} | {ll:.0%} | {po:.0%} | {pl2:.0%} | {pl20:.0%} | {d*100:+.0f} pt | {up[0]:.0%} | {up[1]:.0%} |')
    print('\n### llama-server with its default RAM prompt cache (8192 MiB), Case B, R/A\n')
    print('Saved prompts per server: 1.7B: 8192 MiB / (1,132 tokens x 192 KiB = 212 MiB) = 38; 135M (Mac): 8192 / 24.9 MiB = 329.\n')
    print('| workers | req/worker | ours prefix-load (tenant = group) | llama-server RR, cache-ram 0 | llama-server RR, default (38) | llama-server LL, default (38) |')
    print('|---|---|---|---|---|---|')
    for W in (1, 2, 4):
        for c in (4, 8):
            print(f"| {W} | {c} | {sim_ours(G, W, c, 4, 'prefix-load', None, rate=2):.0%} | {sim_upstream(G, W, c, 'round-robin'):.0%} | "
                  f"{sim_upstream(G, W, c, 'round-robin', ram=38):.0%} | {sim_upstream(G, W, c, 'least-loaded', ram=38):.0%} |")
    for mname in mappings:
        cells = [x for x in gate if x[0] == mname]
        ok = all(d >= 0.10 for *_, d in cells)
        print(f'\nGate ({mname}): prefix-load >= RR + 10 pt in every multi-worker cell: {"PASS" if ok else "FAIL"} '
              f'(min {min(d for *_, d in cells)*100:+.1f} pt)')


if __name__ == '__main__':
    if sys.argv[1:] == ['r4']:
        table_r4(); sys.exit()
    table('Case A (current planned workload)', 8, 1.2)
    table('Case B', 24, 1.2)
    table('Case B, uniform popularity (sensitivity)', 24, 0.0)
