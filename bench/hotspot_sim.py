#!/usr/bin/env python3
"""Hotspot and routing-calibration simulation for Case B (simulation only, 2026-12-22).

Step-level model of our workers behind the gateway, closed loop (W workers x c requests per
worker, no think time). Not a measurement: the step-time model below is an assumption.

Worker (as Scheduler::tick, 32/128): 8 slots, FIFO queue; each step runs every decoder (1 token)
and then prefill chunks of up to 32 tokens per prefilling sequence within a 128-token budget.
Step time = T0 + T_TOK x tokens. The step that finishes a prompt's prefill produces the first
token; 31 more decode steps follow (32 output tokens). Prefix reuse is decided when a request
gets a slot (retained prompt of the same group: prefix tokens skipped); a prompt is retained
(LRU, R = 4) when its prefill finishes.

Gateway (router.go): status (active, queued, queue_ms, hints) refreshed every POLL_MS; its own
in-flight count is live. load = active + queued + inflight. Policies: round-robin,
least-loaded (min load), prefix-only (max hint, then load), prefix-load
(queue_ms + uncached/rate + min(1000, load x penalty) + penalty if no free slot).

Calibration (the rule in docs/ROUTING_WORKLOAD_PLAN.md, here applied to the simulated worker):
on ONE worker, (a) concurrency 1, Case B trace: TTFT vs uncached prompt tokens -> slope =
prefill cost per token, rate = 1/slope; (b) one group (all hits), concurrency 1..16: mean TTFT
vs requests in flight -> slope = queue cost per request (load penalty).
"""
import heapq, random, statistics, sys
from collections import deque

SLOTS, CHUNK, BUDGET, R, OUT = 8, 32, 128, 4, 32
PROMPT, PREFIX = 1107, 996          # Case B, measured in the Mac dry run (mean prompt, same-group reuse)
POLL_MS = 1000.0


def zipf_groups(n_groups, s, n, seed):
    rng = random.Random(seed); w = [1/(j+1)**s for j in range(n_groups)]
    return rng.choices(range(n_groups), weights=w, k=n)


class Worker:
    def __init__(s):
        s.active, s.queue, s.retained = [], deque(), deque()
        s.busy_until = None; s.peak_active = s.peak_queued = 0; s.served = 0
        s.snap = dict(active=0, queued=0, queue_ms=0.0, hints=set())

    def snapshot(s, now):
        s.snap = dict(active=len(s.active), queued=len(s.queue),
                      queue_ms=(now - s.queue[0]['arrive']) if s.queue else 0.0, hints=set(s.retained))


def simulate(keys, W, c, policy, t0, ttok, rate=2.0, penalty=5.0, warm=0.1, levels=None):
    """Returns per-request records and per-worker stats. keys: cache key (group) per request."""
    ws = [Worker() for _ in range(W)]; inflight = [0]*W
    events = []  # (time, seq, kind, worker)
    nxt = iter(range(len(keys))); done = []; rr = [0]; seq = [0]; now = 0.0

    def push(t, kind, k):
        seq[0] += 1; heapq.heappush(events, (t, seq[0], kind, k))

    def route(g):
        if policy == 'round-robin':
            k = rr[0] % W; rr[0] += 1; return k
        best, sel = None, 0
        for k, w in enumerate(ws):
            sn = w.snap; load = sn['active'] + sn['queued'] + inflight[k]
            hit = PREFIX if g in sn['hints'] else 0
            if policy == 'least-loaded': cost = load
            elif policy == 'prefix-only': cost = -hit + load*1e-4
            else:
                cost = sn['queue_ms'] + (PROMPT - hit)/rate + min(1000.0, load*penalty)
                if (SLOTS - sn['active']) * 2048 < PROMPT: cost += penalty
            if best is None or cost < best: best, sel = cost, k
        return sel

    def arrive(t):
        i = next(nxt, None)
        if i is None: return
        g = keys[i]; k = route(g); inflight[k] += 1
        r = dict(id=i, g=g, w=k, arrive=t, first=None)
        ws[k].queue.append(r)
        ws[k].served += 1
        if ws[k].busy_until is None: start_step(k, t)

    def start_step(k, t):
        w = ws[k]
        while w.queue and len(w.active) < SLOTS:
            r = w.queue.popleft(); hit = r['g'] in w.retained
            r['left'] = PROMPT - (PREFIX if hit else 0); r['hit'] = hit; r['out'] = 0; w.active.append(r)
        w.peak_active = max(w.peak_active, len(w.active))
        w.peak_queued = max(w.peak_queued, len(w.queue))  # waiting because all slots are busy
        if not w.active: w.busy_until = None; return
        tokens = sum(1 for r in w.active if r['left'] == 0); room = BUDGET - tokens; plan = []
        for r in w.active:
            if r['left'] > 0 and room > 0:
                n = min(CHUNK, r['left'], room); plan.append((r, n)); room -= n; tokens += n
        w.plan = plan; w.busy_until = t + t0 + ttok*tokens; push(w.busy_until, 'step', k)

    def end_step(k, t):
        w = ws[k]; planned = {id(r): n for r, n in w.plan}; finished = []
        for r in list(w.active):
            if r['left'] == 0:
                r['out'] += 1
                if r['out'] >= OUT: finished.append(r)
            elif id(r) in planned:
                r['left'] -= planned[id(r)]
                if r['left'] == 0:
                    r['first'] = t; r['out'] = 1
                    if r['g'] in w.retained: w.retained.remove(r['g'])
                    w.retained.append(r['g'])
                    if len(w.retained) > R: w.retained.popleft()
        for r in finished:
            w.active.remove(r); inflight[k] -= 1; done.append(r)
        start_step(k, t)
        for _ in finished: arrive(t)

    push(0.0, 'poll', -1)
    for _ in range(W*c): arrive(0.0)
    while events:
        now, _, kind, k = heapq.heappop(events)
        if kind == 'poll':
            for w in ws: w.snapshot(now)
            if len(done) < len(keys): push(now + POLL_MS, 'poll', -1)
        else:
            end_step(k, now)
    done.sort(key=lambda r: r['id']); kept = done[int(len(done)*warm):]
    return kept, ws


def slope(xs, ys):
    """Least-squares slope (python 3.9 has no statistics.linear_regression)."""
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / sum((x-mx)**2 for x in xs)


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs)-1, int(q*len(xs)))]


def calibrate(t0, ttok, seed=5):
    """The pilot procedure on one simulated worker. Returns (prefill tokens/ms, ms per request)."""
    keys = zipf_groups(24, 1.2, 400, seed)
    recs, _ = simulate(keys, 1, 1, 'least-loaded', t0, ttok, warm=0)
    xs = [PROMPT - (PREFIX if r['hit'] else 0) for r in recs]; ys = [r['first'] - r['arrive'] for r in recs]
    slope_a = slope(xs, ys)
    conc = [1, 2, 4, 8, 12, 16]; means = []
    for cc in conc:
        recs, _ = simulate([0]*300, 1, cc, 'least-loaded', t0, ttok, warm=0.2)
        means.append(statistics.fmean(r['first'] - r['arrive'] for r in recs))
    slope_b = slope(conc, means)
    return 1/slope_a, slope_b, dict(zip(conc, [round(m, 1) for m in means]))


def table(t0, ttok, label, rate_cal, pen_cal, n=6000, seed=11):
    keys = zipf_groups(24, 1.2, n, seed)
    print(f'\n### {label}: step = {t0} ms + {ttok} ms/token; Case B, R = 4, 8 slots/worker, status poll {POLL_MS:.0f} ms\n')
    print('| workers | req/worker | policy | busiest worker share (fair) | peak active / 8 | peak queued (all slots busy) | hit rate | TTFT mean | TTFT p95 |')
    print('|---|---|---|---|---|---|---|---|---|')
    pols = [('round-robin', {}), ('least-loaded', {}), ('prefix-only', {}),
            ('prefix-load', dict(rate=2.0, penalty=5.0)), ('prefix-load', dict(rate=rate_cal, penalty=pen_cal))]
    for W in (2, 4):
        for c in (4, 8):
            for pol, kw in pols:
                recs, ws = simulate(keys, W, c, pol, t0, ttok, **kw)
                tt = [r['first'] - r['arrive'] for r in recs]
                share = max(sum(r['w'] == k for r in recs) for k in range(W)) / len(recs)
                b = max(range(W), key=lambda k: sum(r['w'] == k for r in recs))
                name = pol if pol != 'prefix-load' else f"prefix-load ({kw['rate']:.2f} tok/ms, {kw['penalty']:.1f} ms)"
                print(f"| {W} | {c} | {name} | {share:.0%} ({1/W:.0%}) | {ws[b].peak_active} | {ws[b].peak_queued} | "
                      f"{statistics.fmean(r['hit'] for r in recs):.0%} | {statistics.fmean(tt):.0f} | {pct(tt, .95):.0f} |")


if __name__ == '__main__':
    # Assumed GPU step model for SmolLM2-1.7B Q4_K_M (not measured): 12 ms + 0.08 ms/token
    # (decode step of 8 ~ 12.6 ms; a full 128-token step ~ 22 ms).
    for t0, ttok, label in [(12.0, 0.08, 'Assumed GPU step model'), (6.0, 0.05, 'Faster GPU (sensitivity)')]:
        rate, pen, curve = calibrate(t0, ttok)
        print(f'\nCalibration on one simulated worker ({label}): prefill {1/rate:.3f} ms/token -> '
              f'-prefill-rate {rate:.2f}; queue {pen:.1f} ms/request -> -load-penalty {pen:.1f}. '
              f'Mean TTFT (ms) by requests in flight: {curve}')
        print(f'Value of a {PREFIX}-token hit: default {PREFIX/2.0:.0f} ms; calibrated {PREFIX/rate:.0f} ms '
              f'(= {PREFIX/rate/pen:.0f} requests of calibrated load penalty)')
        table(t0, ttok, label, rate, pen)
