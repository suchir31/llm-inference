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


def sim_ours(G, W, c, R, policy):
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
                if policy == 'prefix-load' and inflight[k] >= inflight[least] + 2: k = least
        return k
    for i, g in enumerate(G):
        if len(fifo) >= W*c:
            inflight[fifo.popleft()] -= 1
        k = place(g); hit = g in retained[k]; hits += hit and i >= len(G)//10
        if hit: retained[k].remove(g)
        retained[k].append(g)
        if len(retained[k]) > R: retained[k].popleft()
        inflight[k] += 1; fifo.append(k)
    return hits/(len(G)-len(G)//10)


def sim_upstream(G, W, c, policy, slots=8):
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
        hits += bool(match) and i >= len(G)//10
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


if __name__ == '__main__':
    table('Case A (current planned workload)', 8, 1.2)
    table('Case B', 24, 1.2)
    table('Case B, uniform popularity (sensitivity)', 24, 0.0)
