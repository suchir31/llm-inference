#!/usr/bin/env python3
"""Multi-GPU routing/scaling test (prepared 2026-12-22; NOT run on rented hardware without approval).

One host with >= 4 NVIDIA GPUs; one worker (or one llama-server) per GPU via
CUDA_VISIBLE_DEVICES. Model: SmolLM2-1.7B-Instruct Q4_K_M (Apache-2.0; same ChatML template
and default system prompt as the 135M model, so the worker accepts it without code changes).
Plan: docs/ROUTING_WORKLOAD_PLAN.md ("R = 4 plan").

Cases (traces: bench/p1_workloads.make_trace; tenant = group, see the plan):
  B  24 groups, Zipf 1.2, ~1,000-token shared prefix, ~1,120-token prompts.
     workers {1,2,4} x {4,8} requests/worker; ours round-robin, least-loaded, prefix-only,
     prefix-load (one policy at 1 worker) + llama-server pool (least-loaded dispatch).
  A  8 groups, Zipf 1.2, 141-token shared prefix, ~234-token prompts (the earlier planned trace).
     4 workers x {4,8}; ours round-robin vs prefix-load only.
Ours: 32/128 serving config, 4 retained prompts (R = 8 not accepted). llama-server: its default
RAM prompt cache (--cache-ram 8192, stated explicitly), see the plan for why.

Stages, in order (each refuses to start if the previous one has not passed):
  estimate   print the run matrix, wall time and GPU-hours; refuses if over --budget-gpu-hours
  preflight  nvidia-smi, toolchain, host RAM >= 64 GB, download + SHA-256-check the pinned model
  build      CUDA builds of our engine (build-cuda) and pinned upstream llama-server (build-baseline-cuda)
  validate   adapter vs direct llama.cpp on CUDA, same schedule, R = 4: 0 integration failures (hard gate);
             margin change, flips, trajectory changes reported, not gated
  calibrate  ONE worker, once: prefill cost per token and queue cost per request -> gateway
             -prefill-rate / -load-penalty for the whole matrix (no tuning after routing results)
  run        the matrix, repetition-major (all cells of rep 0, then rep 1, ...); stops before a run
             that would take the host past --budget-gpu-hours
  pilot      2-GPU pilot (separate stage list, see PILOT below): preflight, build, validate, calibrate,
             1 vs 2 workers at 8 requests each (ours least-loaded + llama-server), verdict; max 60 min
  summarize  per case: primary TTFT mean and p95; secondary TTFT p50, tok/s, prefix-hit rate;
             also TPOT/E2E; deltas vs ours round-robin, losses included

  python3 bench/scale_cuda.py all            # on the GPU host
  python3 bench/scale_cuda.py all --dry-run  # locally: Metal, 135M model, 1 worker per case, not performance

PILOT (python3 bench/scale_cuda.py pilot [--dry-run]); rule fixed 2026-12-22 before any pilot:
  PASS = 0 integration failures in validate and 0 failed requests; ours 2-worker tok/s >= 1.7 x
  1-worker tok/s; client and gateway each average < 70% of one core in every run; pilot done
  within 60 minutes of preflight.
  Measurement (approved 2026-12-23, after the RTX 4090 pilot FAILED on client CPU; pass rules and
  thresholds unchanged): every run is a closed loop held for DURATION_S = 60 s of steady load
  (issuing stops at 60 s, in-flight requests then finish), 3 repetitions, identical settings for
  ours and llama-server. The client is bench/run.py with ceil(concurrency / 4) processes sharing one
  request counter (same order, prompts and seeds as the single-process client). CPU is measured over
  the load period only (/proc/<pid>/stat on Linux): the 70% limit applies to EACH client process
  (and the coordinating parent); the total is reported. Gateway/dispatcher CPU: same window, same
  source. Scaling uses the median tok/s over the 3 repetitions. A run whose trace runs out before
  60 s is not ok. The pilot's calibration is the one-time routing calibration:
  the full run adopts it (same GPU model required; otherwise it stops).

2GPU MODE (--mode 2gpu; added 2026-12-23 when the GPU session was cut to 2 GPUs; nothing else changed):
  keeps every matrix run that is valid with 1 or 2 workers (one worker per GPU, never two on one
  GPU) and drops the rest: Case B at 4 workers and all of Case A (defined only at 4 workers).
  42 of the 84 runs, ordered so the most important finish first, each phase repetition-major:
    1 scaling   B, 1 and 2 workers, 8 per worker, ours least-loaded + llama-server (= the pilot's 12 runs)
    2 load      B, 1 and 2 workers, 4 per worker, ours least-loaded + llama-server (12 runs)
    3 routing   B, 2 workers, 8 then 4 per worker, ours round-robin, prefix-only, prefix-load (18 runs)
  Phase 1 is adopted from a PASSED pilot on the same host (same hostname, GPU model, calibration flags,
  duration and trace size); otherwise it runs. Not tested on GPU in this mode: 4-worker scaling,
  routing at 4 workers (hotspots), Case A.

ttft-aware routing is experimental and not part of this matrix.
"""
import argparse, hashlib, json, os, pathlib, shutil, socket, statistics, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'bench'))
import p1_workloads  # noqa: E402

PY = sys.executable
# Toolchains installed by scripts/setup_cuda_host.sh live in ./.tools (Go, CMake venv) and CUDA in /usr/local/cuda.
os.environ['PATH'] = os.pathsep.join([str(ROOT/'.tools/go/bin'), str(ROOT/'.tools/venv/bin'), '/usr/local/cuda/bin', os.environ.get('PATH', '')])
MODEL = dict(name='SmolLM2-1.7B-Instruct Q4_K_M', license='Apache-2.0',
             url='https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/resolve/'
                 '2d4a76a30b4af41ecd395c35725ac11688d4cfe4/smollm2-1.7b-instruct-q4_k_m.gguf',
             sha256='decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33', bytes=1055609536,
             path='models/smollm2-1.7b-instruct-q4_k_m.gguf')
POLICIES = ['round-robin', 'least-loaded', 'prefix-only', 'prefix-load']
GPUS = 4
RETAINED = 4  # retained prompts per worker; R = 8 not accepted (docs/RETAINED_PROMPTS.md)
UPSTREAM_CACHE_RAM_MIB = 8192  # llama-server's default --cache-ram in the pinned version
# Case definitions. trace: keyword arguments of p1_workloads.make_trace besides count and seed.
CASES = {
    'B': dict(trace=dict(popularity='zipf', kind='plain', groups=24, shared_words=745, unique_words=40, tenant_mode='group'),
              workers=[1, 2, 4], per_worker=[4, 8], policies=POLICIES, upstream=True, seed=900,
              # assumed completed requests/s per worker (1.7B, ~1,120-token prompts, many prefill misses)
              rate={4: 2.5, 8: 4.0}),
    'A': dict(trace=dict(overlap=0.7, length='medium', popularity='zipf', kind='plain', tenant_mode='group'),
              workers=[4], per_worker=[4, 8], policies=['round-robin', 'prefix-load'], upstream=False, seed=700,
              rate={4: 6.0, 8: 10.0}),
}
PILOT_SCALING_MIN, PILOT_CPU_MAX_PCT, PILOT_MAX_H = 1.7, 70.0, 1.0
RUN_OVERHEAD_S = 50   # start workers + load model + warm-up + stop + 10 s pause (assumed)
DURATION_S = 60       # steady closed-loop load per run (dry run: DRY_DURATION_S, functional only)
DRY_DURATION_S = 10
DRAIN_S = 10          # in-flight requests finishing after issuing stops (assumed; ~1 s seen on the RTX 4090)
CLIENT_SLOTS_PER_PROCESS = 4  # run.py --processes = ceil(concurrency / 4)
# Trace rows per run = workers x this x duration: above any rate seen (RTX 4090, 1.7B, Case B: 16 req/s
# per worker), so the trace does not run out; a run that does run out is not ok.
TRACE_REQ_S_PER_WORKER = {'B': 30, 'A': 80}
SETUP_H = 0.9         # preflight + model download + two CUDA builds + validation + calibration (assumed)
SETUP_H_AFTER_PILOT = 0.15  # same host after the pilot: incremental builds, validation; calibration adopted
PILOT_SETUP_H = 0.25  # pilot before its runs: preflight, model, builds, validate, calibrate (2026-12-23 pod: 6-8 min)


class Cfg:
    def __init__(self, a):
        self.dry = a.dry_run; self.pilot = a.stage == 'pilot'
        self.two = getattr(a, 'mode', 'full') == '2gpu' and not self.pilot
        self.out = ROOT/('artifacts/scale-cuda' + ('-pilot' if self.pilot else '-2gpu' if self.two else '') + ('-dryrun' if self.dry else ''))
        self.gpus = 2 if self.pilot or self.two else GPUS
        self.build = ROOT/('build-metal' if self.dry else 'build-cuda')
        self.upstream = ROOT/('build-baseline-metal' if self.dry else 'build-baseline-cuda')
        self.model = ROOT/('models/model.gguf' if self.dry else MODEL['path'])
        self.cases = {k: dict(v) for k, v in CASES.items() if k in a.cases}
        if self.dry:  # one worker per case; B at 8 per worker exercises 8 active + 4 retained
            self.cases.get('B', {}).update(workers=[1], per_worker=[8])
            self.cases.get('A', {}).update(workers=[1], per_worker=[4])
        self.reps = 1 if self.dry else a.reps
        self.duration = a.duration_s or (DRY_DURATION_S if self.dry else DURATION_S)
        if not self.dry and self.duration < DURATION_S: sys.exit(f'--duration-s must be >= {DURATION_S} on the GPU host')
        self.requests = a.requests  # trace rows per run; 0 = sized from the duration (trace_rows)
        self.budget = a.budget_gpu_hours
        if self.pilot:  # Case B trace, 1 vs 2 workers x 8 requests, ours least-loaded + llama-server, 3 reps
            self.cases = {'B': dict(CASES['B'], workers=[1, 2], per_worker=[8], policies=['least-loaded'])}
            self.reps = a.reps
            self.budget = self.gpus * PILOT_MAX_H
        if self.two:  # Case B at 1 and 2 workers only; dry run keeps 3 reps so pilot adoption is exercised
            self.cases = {'B': dict(CASES['B'], workers=[1, 2])}
            self.reps = a.reps
        self.gateway_port, self.worker_port, self.up_port, self.dispatch_port = (8180, 9201, 9301, 8190)
        self.pause_s = 2 if self.dry else 10


def sh(args, env=None, **kw):
    return subprocess.run(args, cwd=ROOT, env={**os.environ, **(env or {})}, **kw)


def systems(case, w):
    ours = [('ours', p) for p in (['least-loaded'] if w == 1 and len(case['policies']) > 2 else case['policies'])]
    return ours + ([('upstream', 'least-loaded')] if case['upstream'] else [])


TWO_GPU_PHASES = [  # (phase, [(workers, per_worker)], ours policies, llama-server too)
    ('scaling', [(1, 8), (2, 8)], ['least-loaded'], True),
    ('load', [(1, 4), (2, 4)], ['least-loaded'], True),
    ('routing', [(2, 8), (2, 4)], ['round-robin', 'prefix-only', 'prefix-load'], False),
]


def cells_2gpu(c):
    """2gpu mode: phases in priority order; within a phase repetition-major, system order rotated per rep."""
    out = []
    for phase, wl, pols, up in TWO_GPU_PHASES:
        for rep in range(c.reps):
            for w, pw in wl:
                group = [('ours', p) for p in pols] + ([('upstream', 'least-loaded')] if up else [])
                k = rep % len(group); order = group[k:] + group[:k]
                out += [dict(case='B', workers=w, per_worker=pw, concurrency=w*pw, system=s, policy=p, rep=rep, phase=phase)
                        for s, p in order]
    return out


def cells(c):
    """Repetition-major: every cell of rep 0 (both cases), then rep 1, ... so a budget stop leaves whole reps."""
    if c.two: return cells_2gpu(c)
    out = []
    for rep in range(c.reps):
        for cname, case in c.cases.items():
            for w in case['workers']:
                for pw in case['per_worker']:
                    group = systems(case, w)
                    k = rep % len(group); order = group[k:] + group[:k]  # rotate order per repetition
                    out += [dict(case=cname, workers=w, per_worker=pw, concurrency=w*pw, system=s, policy=p, rep=rep)
                            for s, p in order]
    return out


def name(x):
    return f"{x['case']}-w{x['workers']}-c{x['concurrency']}-{x['system']}-{x['policy']}-r{x['rep']}"


def pilot_gpu_hours_here(c):
    """GPU-hours already used by a pilot on this same host (all GPUs billed), charged to the full budget."""
    d = ROOT/('artifacts/scale-cuda-pilot' + ('-dryrun' if c.dry else ''))
    if c.pilot or not (d/'pilot_verdict.json').exists() or not (d/'preflight.json').exists(): return 0.0
    if json.loads((d/'preflight.json').read_text()).get('hostname') != socket.gethostname(): return 0.0
    g = len(gpus()) or GPUS
    return g * json.loads((d/'pilot_verdict.json').read_text())['elapsed_min'] / 60


def run_seconds(c, x):
    return RUN_OVERHEAD_S + c.duration + DRAIN_S


def trace_rows(c, x):
    return c.requests or int(x['workers'] * TRACE_REQ_S_PER_WORKER[x['case']] * c.duration)


def client_processes(concurrency):
    return -(-concurrency // CLIENT_SLOTS_PER_PROCESS)


def pilot_runs_adoptable(c, routing_flags=None):
    """2gpu mode: ok pilot runs that are identical to phase-1 cells, from a PASSED pilot on this host
    (dry run: the dry pilot, whose verdict is 'not applicable'). Same name (case, workers, concurrency,
    system, policy, rep), routing flags, duration and trace size. {name: record}."""
    if not c.two: return {}
    d = ROOT/('artifacts/scale-cuda-pilot' + ('-dryrun' if c.dry else ''))
    try:
        v = json.loads((d/'pilot_verdict.json').read_text()); pre = json.loads((d/'preflight.json').read_text())
        rs = [json.loads(l) for l in (d/'runs.jsonl').read_text().splitlines() if l.strip()]
    except (OSError, ValueError): return {}
    if not (v.get('verdict') == 'PASS' or (c.dry and v.get('verdict', '').startswith('NOT APPLICABLE'))): return {}
    if pre.get('hostname') != socket.gethostname(): return {}
    if not c.dry and (c.out/'preflight.json').exists():
        if json.loads((c.out/'preflight.json').read_text()).get('gpu0_name') != pre.get('gpu0_name'): return {}
    want = {name(x): x for x in cells(c) if x['phase'] == 'scaling'}
    out = {}
    for r in rs:
        x = want.get(r.get('name'))
        if (x and r.get('status') == 'ok' and r.get('duration_s') == c.duration and r.get('trace_requests') == trace_rows(c, x)
                and (routing_flags is None or r.get('routing_flags') == routing_flags)):
            out[r['name']] = dict(r, adopted_from=str(d/'runs'/r['name']), phase='scaling')
    return out


def estimate(c):
    used = pilot_gpu_hours_here(c); setup = SETUP_H_AFTER_PILOT if used else (PILOT_SETUP_H if c.pilot else SETUP_H)
    adopt = pilot_runs_adoptable(c)
    xs = [x for x in cells(c) if name(x) not in adopt]; run_h = sum(run_seconds(c, x) for x in xs) / 3600; wall_h = run_h + setup
    if c.two:
        for ph, *_ in TWO_GPU_PHASES:
            n = sum(x['phase'] == ph for x in cells(c)); m = sum(x['phase'] == ph for x in xs)
            print(f'phase {ph}: {n} runs, {m} to run ({n-m} adopted from the pilot), {m*run_seconds(c, {})/60:.0f} min')
        print(f'2gpu mode: {len(cells(c))} runs kept, 42 of the full 84 dropped (B at 4 workers, Case A): not tested on GPU')
    for cname in c.cases:
        n = sum(x['case'] == cname for x in xs); h = sum(run_seconds(c, x) for x in xs if x['case'] == cname) / 3600
        print(f'case {cname}: {n} runs, {h:.2f} h')
    print(f'runs: {len(xs)} ({c.reps} reps, {c.duration:.0f} s of load each); run time {run_h:.2f} h + setup {setup} h = wall {wall_h:.2f} h')
    print(f'GPU-hours on one {c.gpus}-GPU host (all {c.gpus} billed throughout): {c.gpus*wall_h:.1f} (budget {c.budget})')
    print(f'assumptions: per run {RUN_OVERHEAD_S} s overhead + {c.duration:.0f} s load + {DRAIN_S} s drain')
    if used: print(f'pilot on this host already used {used:.1f} GPU-hours; remaining budget {c.budget-used:.1f}')
    if not c.dry and c.gpus*wall_h > c.budget - used:
        sys.exit(f'STOP: estimate {c.gpus*wall_h:.1f} GPU-hours exceeds the remaining budget of {c.budget-used:.1f}')
    return len(xs), wall_h


def gpus():
    if not shutil.which('nvidia-smi'): return []
    p = sh(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version', '--format=csv,noheader'],
           capture_output=True, text=True)
    return [l.strip() for l in p.stdout.splitlines() if l.strip()] if p.returncode == 0 else []


def gpu_snapshot():
    if not shutil.which('nvidia-smi'): return 'nvidia-smi unavailable'
    p = sh(['nvidia-smi', '--query-gpu=index,temperature.gpu,clocks.sm,utilization.gpu,memory.used,power.draw',
            '--format=csv,noheader'], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else 'nvidia-smi unavailable'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def fingerprint(c):
    return sha256(c.model) + ':smollm-chat-v1'


def host_limits(fs='/', cpus=None, ram=None):
    """CPUs and bytes of RAM this process may use: the smaller of the machine's and the container's
    (cgroup v2 cpu.max / memory.max, or v1 cpu.cfs_quota_us / memory.limit_in_bytes). In a container
    os.cpu_count() and SC_PHYS_PAGES report the whole host. fs, cpus and ram exist for tests."""
    p = pathlib.Path(fs)
    if cpus is None: cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    if ram is None: ram = os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')
    def read(rel):
        try: return (p/rel).read_text().split()
        except (OSError, ValueError): return None
    q = read('sys/fs/cgroup/cpu.max')
    if q and q[0] != 'max':
        cpus = min(cpus, max(1, int(q[0]) // int(q[1])))
    elif not q:
        quota, period = read('sys/fs/cgroup/cpu/cpu.cfs_quota_us'), read('sys/fs/cgroup/cpu/cpu.cfs_period_us')
        if quota and period and int(quota[0]) > 0: cpus = min(cpus, max(1, int(quota[0]) // int(period[0])))
    m = read('sys/fs/cgroup/memory.max') or read('sys/fs/cgroup/memory/memory.limit_in_bytes')
    if m and m[0] != 'max': ram = min(ram, int(m[0]))
    return cpus, ram


def preflight(c):
    c.out.mkdir(parents=True, exist_ok=True); rep = {}
    if not c.dry:
        g = gpus(); rep['gpus'] = g
        need_gpus = max(w for k in c.cases.values() for w in k['workers'])
        if len(g) < need_gpus: sys.exit(f'need {need_gpus} GPUs, found {len(g)}: {g}')
        cpus, ram = host_limits(); rep['host_ram_bytes'] = ram; rep['host_cpus'] = cpus  # container limits if any
        # Machine spec: >= 64 GB system RAM (llama-server may hold 8 GiB of prompt cache per server, 32 GiB for four);
        # the 2-GPU pilot needs >= 32 GB (2 x 8 GiB + headroom).
        need = 32e9 if c.pilot or c.two else 64e9  # 2gpu: two llama-servers, as in the pilot
        if ram < need: sys.exit(f'host RAM {ram/1e9:.1f} GB < {need/1e9:.0f} GB required (llama-server prompt caches)')
        rep['gpu0_name'] = g[0].split(',')[1].strip() if ',' in g[0] else g[0]
        for tool in ('cmake', 'nvcc', 'go', 'curl'):
            if not shutil.which(tool): sys.exit(f'missing tool: {tool}')
        m = ROOT/MODEL['path']
        if not m.exists():
            m.parent.mkdir(parents=True, exist_ok=True)
            sh(['curl', '-fL', '-o', str(m), MODEL['url']], check=True)
        if sha256(m) != MODEL['sha256']: sys.exit('model SHA-256 mismatch')
    rep['model'] = str(c.model); rep['model_sha256'] = sha256(c.model); rep['started'] = time.time()
    rep['hostname'] = socket.gethostname()
    (c.out/'preflight.json').write_text(json.dumps(rep, indent=1)); print('preflight ok', rep.get('gpus', 'dry run'))


def build(c):
    if c.dry:
        for b in (c.build/'worker', c.build/'gateway', c.build/'serving_validation', c.upstream/'bin/llama-server'):
            if not b.exists(): sys.exit(f'dry run needs existing local build: {b}')
        print('build: dry run reuses build-metal and build-baseline-metal'); return
    logs = c.out/'build'; logs.mkdir(parents=True, exist_ok=True)
    jobs = str(host_limits()[0])  # a bare -j starts every compile at once (hundreds of nvcc processes)
    steps = [
        ['cmake', '-S', 'engine', '-B', str(c.build), '-DCMAKE_BUILD_TYPE=Release', '-DWITH_LLAMA=ON', '-DGGML_CUDA=ON',
         '-DCMAKE_CUDA_ARCHITECTURES=native'],
        ['cmake', '--build', str(c.build), '-j', jobs],
        ['cmake', '-S', 'third_party/llama.cpp', '-B', str(c.upstream), '-DCMAKE_BUILD_TYPE=Release', '-DGGML_CUDA=ON',
         '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
         '-DCMAKE_CUDA_ARCHITECTURES=native'],
        ['cmake', '--build', str(c.upstream), '--target', 'llama-server', '-j', jobs],
        ['go', '-C', 'gateway', 'build', '-o', str(c.build/'gateway'), './cmd/gateway'],
    ]
    for i, s in enumerate(steps):
        with open(logs/f'step{i}.log', 'w') as f:
            if sh(s, stdout=f, stderr=subprocess.STDOUT).returncode: sys.exit(f'build step failed: {s} (see {f.name})')
    print('build ok')


RETAINED = 4  # retained prompts per worker; R = 8 not accepted (docs/RETAINED_PROMPTS.md)


def validate(c):
    """GPU correctness rule (fixed 2026-12-22, docs/ROUTING_WORKLOAD_PLAN.md):
    HARD GATE: adapter vs direct llama.cpp, same schedule, same R: 0 integration failures
    (and at least one comparison). REPORTED, NOT GATED: per-scenario margin change,
    next-token flips, trajectory changes, strict failures. The Metal/135M limit 0.018982
    does not transfer to CUDA/1.7B. No Metal limit or past result changes."""
    import p3_numeric
    d = c.out/'validate'; d.mkdir(parents=True, exist_ok=True)
    with open(d/'results.jsonl', 'w') as f, open(d/'stderr.log', 'w') as e:
        rc = sh([str(c.build/'serving_validation'), str(c.model), 'tests/fixtures/p02-heldout.json', '99',
                 '0', '32', '128', '0', str(RETAINED)],
                env={'CUDA_VISIBLE_DEVICES': '0'}, stdout=f, stderr=e).returncode
    summ = [json.loads(l) for l in (d/'results.jsonl').read_text().splitlines() if '"summary"' in l]
    if not summ: sys.exit(f'validation produced no summary (exit {rc}); see {d}/stderr.log')
    s = summ[-1]; s['exit'] = rc; s['retained'] = RETAINED
    per = p3_numeric.summarize(d/'results.jsonl')['scenarios']
    s['reported_not_gated'] = {sc: {k: v[k] for k in ('max_abs', 'max_margin_delta', 'next_token_flips',
                                                       'trajectory_changes', 'strict_failures', 'min_top5_overlap')}
                               for sc, v in per.items()}
    (d/'summary.json').write_text(json.dumps(s, indent=1))
    print('validate:', json.dumps({k: s[k] for k in ('integration_comparisons', 'integration_failures', 'retained', 'exit')}))
    for sc, v in s['reported_not_gated'].items(): print('  reported, not gated:', sc, json.dumps(v))
    if s.get('integration_comparisons', 0) < 1 or s['integration_failures'] != 0:
        sys.exit('STOP: adapter-vs-direct integration failures (or no comparisons) on this backend; do not run the matrix')
    print('validate ok: 0 integration failures (margin/flips/trajectories reported, not gating)')


def wait(url, timeout=300):
    end = time.time()+timeout
    while time.time() < end:
        try:
            if urllib.request.urlopen(url, timeout=1).status == 200: return True
        except Exception:  # noqa: BLE001
            time.sleep(.5)
    return False


def start(c, x, d):
    procs, fp, urls = [], fingerprint(c), []
    logs = d/'logs'; logs.mkdir(parents=True, exist_ok=True)
    for i in range(x['workers']):
        env = {'CUDA_VISIBLE_DEVICES': str(i)}
        if x['system'] == 'ours':
            port = c.worker_port+i
            cmd = [str(c.build/'worker'), '--backend', 'llama', '--model', str(c.model), '--fingerprint', fp,
                   '--port', str(port), '--slots', '8', '--context', '2048', '--budget', '128', '--chunk', '32',
                   '--retained', str(RETAINED), '--gpu-layers', '99']
            ready = f'http://127.0.0.1:{port}/readyz'
        else:
            port = c.up_port+i
            cmd = [str(c.upstream/'bin/llama-server'), '-m', str(c.model), '--host', '127.0.0.1', '--port', str(port),
                   '--alias', 'cluster-model', '-np', '8', '-c', str(8*2048), '--kv-unified', '--kv-unified-per-slot',
                   '2048', '-b', '128', '-ub', '128', '-t', '4', '-tb', '4', '-ngl', '99', '--cache-ram', str(UPSTREAM_CACHE_RAM_MIB),
                   '--no-context-shift']
            ready = f'http://127.0.0.1:{port}/health'
        f = open(logs/f'{x["system"]}{i}.log', 'w')
        procs.append(dict(name=f'{x["system"]}{i}', proc=subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env},
                                                                        stdout=f, stderr=subprocess.STDOUT), argv=cmd, env=env))
        urls.append((f'http://127.0.0.1:{port}', ready))
    for u, r in urls:
        if not wait(r): raise RuntimeError(f'not ready: {r}')
    if x['system'] == 'ours':
        cmd = [str(c.build/'gateway'), '-listen', f'127.0.0.1:{c.gateway_port}', '-workers', ','.join(u for u, _ in urls),
               '-policy', x['policy'], '-fingerprint', fp, '-serving-config', 'c32-b128-w0', '-worker-slots', '8',
               '-tenant-limit', str(x['concurrency'])] + x.get('gateway_extra', [])  # tenant = group: a hot group may hold every slot
        front = f'http://127.0.0.1:{c.gateway_port}'; ready = front+'/readyz'
    else:
        cmd = [PY, 'bench/dispatch.py', '--urls', ','.join(u for u, _ in urls), '--policy', x['policy'],
               '--listen', f'127.0.0.1:{c.dispatch_port}', '--log', str(d/'dispatch.jsonl')]
        front = f'http://127.0.0.1:{c.dispatch_port}'; ready = front+'/health'
    f = open(logs/'front.log', 'w')
    procs.append(dict(name='front', proc=subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT), argv=cmd, env={}))
    if not wait(ready, 60): raise RuntimeError(f'front not ready: {ready}')
    state = dict(processes=[dict(name=p['name'], pid=p['proc'].pid, args=p['argv'], env=p['env']) for p in procs])
    (d/'state.json').write_text(json.dumps(state, indent=1))
    return front, procs


def stop(procs):
    for p in reversed(procs):
        p['proc'].terminate()
    for p in procs:
        try: p['proc'].wait(timeout=15)
        except subprocess.TimeoutExpired: p['proc'].kill()


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs)-1, int(q*len(xs)))] if xs else None


CAL_LEVELS = [1, 2, 4, 8, 12, 16]


def slope(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys)) / sum((x-mx)**2 for x in xs)


def calibrate(c):
    """Routing calibration rule (fixed 2026-12-22, docs/ROUTING_WORKLOAD_PLAN.md): measure on ONE
    worker, once, before the matrix; the matrix uses these values; no tuning after any routing
    result. (a) prefill cost per token: concurrency 1, Case B trace, TTFT vs uncached prompt tokens
    (least squares) -> -prefill-rate = 1/slope. (b) queue cost per request: one group (all hits after
    the first), concurrency 1..16 (gateway admits 16, so requests beyond 8 queue at the worker as in
    a hotspot), mean TTFT vs requests in flight -> -load-penalty = slope."""
    out = c.out/'calibration.json'
    pilot_cal = ROOT/('artifacts/scale-cuda-pilot' + ('-dryrun' if c.dry else ''))/'calibration.json'
    if not c.pilot and pilot_cal.exists() and not out.exists():
        cal = json.loads(pilot_cal.read_text()); here = json.loads((c.out/'preflight.json').read_text()).get('gpu0_name')
        if not c.dry and cal.get('gpu0_name') != here:
            sys.exit(f"STOP: pilot calibration was measured on {cal.get('gpu0_name')}, this host has {here}; needs a decision")
        cal['adopted_from'] = str(pilot_cal); out.write_text(json.dumps(cal, indent=1))
        print('calibration adopted from the pilot:', json.dumps(cal)); return
    if out.exists() and not c.dry:
        sys.exit(f'calibration already done ({out}); the rule allows one measurement: not repeating')
    if not (c.out/'validate/summary.json').exists(): sys.exit('calibrate refused: validate has not passed')
    d = c.out/'calibrate'; d.mkdir(parents=True, exist_ok=True)
    x = dict(case='B', workers=1, per_worker=16, concurrency=16, system='ours', policy='least-loaded', rep=0,
             gateway_extra=['-max-active', '16'])
    front, procs = start(c, x, d)
    def go(name, rows, conc):
        (d/f'{name}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        p = sh([PY, 'bench/run.py', '--url', front, '--trace', str(d/f'{name}.jsonl'), '--concurrency', str(conc),
                '--timeout-ms', '120000', '--warmup', '0', '--state', str((d/f'{name}-state.json').relative_to(ROOT)),
                '--policy', 'calibrate', '--backend', 'worker-cuda', '--output', str(d/name)], capture_output=True, text=True)
        if p.returncode: (d/f'{name}-stderr.txt').write_text(p.stderr); raise RuntimeError(f'calibration run {name} failed')
        return [json.loads(l) for l in (d/name/'requests.jsonl').read_text().splitlines() if l.strip()]
    try:
        rs = [r for r in go('prefill', p1_workloads.make_trace(40 if c.dry else 160, 1900, tenants=16, **CASES['B']['trace']), 1)
              if r.get('success') and r.get('ttft_ms') is not None and r.get('reused_tokens') is not None]
        xs = [r['prompt_tokens']-r['reused_tokens'] for r in rs]; ys = [r['ttft_ms'] for r in rs]
        a = slope(xs, ys)
        one = dict(CASES['B']['trace'], groups=1)
        means = {}
        for k in CAL_LEVELS:
            rs = go(f'queue-c{k}', p1_workloads.make_trace(max(24 if c.dry else 48, 4*k), 2900+k, tenants=16, **one), k)
            hits = [r['ttft_ms'] for r in rs if r.get('success') and r.get('reused_tokens')]
            means[k] = statistics.fmean(hits)
        b = slope(list(means), list(means.values()))
    finally:
        stop(procs)
    res = dict(prefill_ms_per_token=a, prefill_rate_tok_per_ms=(1/a if a > 0 else None), load_penalty_ms=b,
               uncached_range=[min(xs), max(xs)], prefill_points=len(xs), queue_mean_ttft_ms=means,
               measured=time.strftime('%Y-%m-%d %H:%M:%S'), dry_run=c.dry,
               gpu0_name=json.loads((c.out/'preflight.json').read_text()).get('gpu0_name') if (c.out/'preflight.json').exists() else None,
               rule='one worker, measured once, set before the matrix; no tuning after routing results')
    out.write_text(json.dumps(res, indent=1)); print('calibration:', json.dumps(res))
    if a <= 0 or b < 0:
        sys.exit('STOP: calibration gave a non-positive prefill cost or negative queue cost; do not run the matrix')
    print(f'calibration ok: -prefill-rate {1/a:.3f} -load-penalty {b:.2f} (value of a 996-token hit: {996*a:.0f} ms)')


def run(c, resume):
    if not (c.out/'validate/summary.json').exists() or json.loads((c.out/'validate/summary.json').read_text())['integration_failures']:
        sys.exit('run refused: validate has not passed')
    cf = c.out/'calibration.json'
    if not cf.exists(): sys.exit('run refused: calibrate has not run')
    cal = json.loads(cf.read_text())
    if not cal.get('prefill_rate_tok_per_ms') or cal['load_penalty_ms'] < 0: sys.exit('run refused: calibration invalid')
    routing_flags = ['-prefill-rate', f"{cal['prefill_rate_tok_per_ms']:.4f}", '-load-penalty', f"{cal['load_penalty_ms']:.3f}"]
    pre = c.out/'preflight.json'
    started = json.loads(pre.read_text()).get('started', time.time()) if pre.exists() else time.time()
    pilot_used = pilot_gpu_hours_here(c)
    log = c.out/'runs.jsonl'
    done = {json.loads(l)['name'] for l in log.read_text().splitlines() if '"ok"' in l} if resume and log.exists() else set()
    adopt = pilot_runs_adoptable(c, routing_flags)
    if c.two: print(f'2gpu: {len(adopt)} scaling runs adopted from the pilot, {len(cells(c))-len(adopt)} to run')
    with log.open('a') as L:
        for n, r in adopt.items():
            if n not in done: L.write(json.dumps(r)+'\n'); done.add(n); print(n, 'adopted from the pilot')
        L.flush()
        for x in cells(c):
            n = name(x)
            if n in done: continue
            used = c.gpus*((time.time()-started)/3600 + run_seconds(c, x)/3600) + pilot_used
            if not c.dry and used > c.budget:
                print(f'STOP before {n}: would reach {used:.1f} GPU-hours (budget {c.budget})'); break
            d = c.out/'runs'/n; d.mkdir(parents=True, exist_ok=True)
            case = c.cases[x['case']]
            x = dict(x, gateway_extra=routing_flags)
            # one trace per (case, workers, rep), shared by every system and policy of that cell
            tf = c.out/'traces'/f"{x['case']}-w{x['workers']}-r{x['rep']}.jsonl"
            if not tf.exists():
                tf.parent.mkdir(parents=True, exist_ok=True)
                rows = p1_workloads.make_trace(trace_rows(c, x), case['seed']+x['rep'], tenants=16, **case['trace'])
                tf.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            rec = dict(name=n, **{k: v for k, v in x.items() if k != 'gateway_extra'}, routing_flags=routing_flags, gpu_before=None if c.dry else gpu_snapshot())
            try:
                front, procs = start(c, x, d)
            except Exception as e:  # noqa: BLE001
                rec.update(status=f'start_failed: {e}'); L.write(json.dumps(rec)+'\n'); L.flush(); print(n, rec['status']); continue
            try:
                fpid = next(q['proc'].pid for q in procs if q['name'] == 'front')
                nproc = client_processes(x['concurrency'])
                args = [PY, 'bench/run.py', '--url', front, '--trace', str(tf), '--concurrency', str(x['concurrency']),
                        '--processes', str(nproc), '--duration-s', str(c.duration), '--cpu-pid', f'front={fpid}',
                        '--timeout-ms', '120000', '--warmup', '0', '--state', str((d/'state.json').relative_to(ROOT)),
                        '--policy', f"{x['system']}-{x['policy']}", '--backend', 'upstream-cuda' if x['system'] == 'upstream' else 'worker-cuda',
                        '--output', str(d/'run')]
                if x['system'] == 'upstream': args.append('--llama-server')
                p = sh(args, capture_output=True, text=True)
                if p.returncode:
                    (d/'run-stderr.txt').write_text(p.stderr); rec['status'] = f'run_failed:{p.returncode}'
                else:
                    rs = [json.loads(l) for l in (d/'run/requests.jsonl').read_text().splitlines() if l.strip()]
                    ok = [r for r in rs if r.get('success')]; s = json.loads((d/'run/summary.json').read_text())
                    get = lambda k: [r[k] for r in ok if r.get(k) is not None]
                    cpu, dur = s['cpu'], s['duration']
                    # % of one core over the load period; the 70% limit applies to each client process
                    rec.update(cpu_method=cpu['method'], cpu_client_pct=cpu['client_max_pct'], cpu_client_total_pct=cpu['client_total_pct'],
                               cpu_client_processes=[q['cpu_pct'] for q in cpu['client_processes']], cpu_coordinator_pct=cpu['coordinator_pct'],
                               cpu_front_pct=cpu['monitored'].get('front'),  # gateway (ours) or dispatcher (upstream)
                               client_processes=len(cpu['client_processes']), load_s=cpu['load_s'], duration_s=dur['target_s'],
                               last_issue_s=dur['last_issue_s'], trace_requests=dur['trace_requests'], trace_exhausted=dur['trace_exhausted'])
                    rec.update(status='trace_exhausted' if dur['trace_exhausted'] else 'ok', requests=len(rs), successes=len(ok),
                               ttft_mean=statistics.fmean(get('ttft_ms')) if get('ttft_ms') else None,
                               ttft_p50=pct(get('ttft_ms'), .5), ttft_p95=pct(get('ttft_ms'), .95),
                               prompt_tokens_mean=statistics.fmean(get('prompt_tokens')) if get('prompt_tokens') else None,
                               reuse_source=sorted({str(r.get('reuse_source')) for r in ok}),
                               tpot_p50=pct(get('tpot_ms'), .5), tpot_p95=pct(get('tpot_ms'), .95),
                               e2e_p50=pct(get('latency_ms'), .5), e2e_p95=pct(get('latency_ms'), .95),
                               output_tok_s=s.get('output_tokens_per_s'), cache_hit_token_ratio=s.get('cache_hit_token_ratio'))
            finally:
                stop(procs); rec['gpu_after'] = None if c.dry else gpu_snapshot()
            L.write(json.dumps(rec)+'\n'); L.flush()
            print(n, rec['status'], 'ttft mean/p95', rec.get('ttft_mean'), rec.get('ttft_p95'), 'tok/s', rec.get('output_tok_s'),
                  'hit', rec.get('cache_hit_token_ratio'), flush=True)
            time.sleep(c.pause_s)


def pilot_checks(v, rs, reps):
    """Pilot pass rules (unchanged from 2026-12-22) over 4 cells x reps runs. Scaling: median tok/s per
    (system, workers) over the reps. CPU: every run, each client process (max) and the front."""
    ok = [r for r in rs.values() if r.get('status') == 'ok']
    by = {}
    for r in ok: by.setdefault((r['system'], r['workers']), []).append(r['output_tok_s'])
    tok = {k: statistics.median(xs) for k, xs in by.items()}
    ratio = lambda s: tok[(s, 2)]/tok[(s, 1)] if (s, 1) in tok and (s, 2) in tok else None
    scale, up = ratio('ours'), ratio('upstream')
    under = lambda r, k: r.get(k) is not None and r[k] < PILOT_CPU_MAX_PCT
    checks = {
        'integration failures = 0': v['integration_failures'] == 0 and v.get('integration_comparisons', 0) > 0,
        'all runs ok, 0 failed requests': len(ok) == len(rs) == 4*reps and all(r['successes'] == r['requests'] for r in ok),
        f'ours scaling >= {PILOT_SCALING_MIN}x': scale is not None and scale >= PILOT_SCALING_MIN,
        f'client CPU < {PILOT_CPU_MAX_PCT:.0f}% of a core (each client process)': bool(ok) and all(under(r, 'cpu_client_pct') for r in ok),
        f'gateway/dispatcher CPU < {PILOT_CPU_MAX_PCT:.0f}% of a core': bool(ok) and all(under(r, 'cpu_front_pct') for r in ok)}
    return checks, scale, up, tok


def pilot_verdict(c):
    pre = json.loads((c.out/'preflight.json').read_text()); elapsed_h = (time.time()-pre['started'])/3600
    v = json.loads((c.out/'validate/summary.json').read_text())
    rs = {r['name']: r for r in (json.loads(l) for l in (c.out/'runs.jsonl').read_text().splitlines() if l.strip())}
    checks, scale, up, tok = pilot_checks(v, rs, c.reps)
    checks[f'done within {PILOT_MAX_H*60:.0f} min'] = elapsed_h <= PILOT_MAX_H
    res = dict(checks=checks, ours_scaling=scale, upstream_scaling=up, elapsed_min=elapsed_h*60, reps=c.reps,
               median_tok_s={f'{s}-w{w}': t for (s, w), t in sorted(tok.items())},
               runs={n: {k: r.get(k) for k in ('status', 'output_tok_s', 'ttft_mean', 'ttft_p95', 'cache_hit_token_ratio',
                                                 'cpu_client_pct', 'cpu_client_total_pct', 'cpu_client_processes', 'cpu_front_pct',
                                                 'cpu_method', 'load_s', 'last_issue_s', 'trace_exhausted', 'successes', 'requests')}
                     for n, r in rs.items()},
               verdict=('NOT APPLICABLE (dry run: one Mac GPU shared by both workers)' if c.dry else
                        'PASS' if all(checks.values()) else 'FAIL'))
    (c.out/'pilot_verdict.json').write_text(json.dumps(res, indent=1))
    for k, val in checks.items(): print(f"  {'ok  ' if val else 'FAIL'} {k}")
    print(f"pilot: ours scaling {scale and round(scale, 2)}x, llama-server {up and round(up, 2)}x, {elapsed_h*60:.0f} min -> {res['verdict']}")


def summarize(c):
    log = c.out/'runs.jsonl'
    rs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
    last = {r['name']: r for r in rs if r.get('status') == 'ok'}
    failed = sorted({r['name'] for r in rs if r.get('status') != 'ok'} - set(last))
    groups = {}
    for r in last.values(): groups.setdefault((r.get('case', 'A'), r['workers'], r['per_worker'], r['system'], r['policy']), []).append(r)
    def med(g, k):
        v = [x[k] for x in g if x.get(k) is not None]; return statistics.median(v) if v else None
    f = lambda v, d=1: '—' if v is None else f'{v:.{d}f}'
    pc = lambda v: '—' if v is None else f'{v:.0%}'
    lines = []
    for cname in sorted({k[0] for k in groups}):
        lines += [f'\n### Case {cname}\n', 'Primary: TTFT mean and p95. Secondary: TTFT p50, tok/s, prefix-hit rate. Medians over reps; '
                  'every row reported, losses included.\n',
                  '| workers | req/worker | system | policy | n | **TTFT mean** | **TTFT p95** | TTFT p50 | tok/s | hit rate | '
                  'TPOT p50 | TPOT p95 | E2E p50 | E2E p95 | failures | mean vs RR | p95 vs RR |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for k in sorted(k for k in groups if k[0] == cname):
            g = groups[k]; rr = groups.get((cname, k[1], k[2], 'ours', 'round-robin'))
            delta = lambda m: '—' if not rr or k[3:] == ('ours', 'round-robin') or med(g, m) is None else f'{100*(med(g, m)/med(rr, m)-1):+.0f}%'
            fails = sum(x['requests']-x['successes'] for x in g)
            lines.append(f"| {k[1]} | {k[2]} | {k[3]} | {k[4]} | {len(g)} | {f(med(g,'ttft_mean'))} | {f(med(g,'ttft_p95'))} | "
                         f"{f(med(g,'ttft_p50'))} | {f(med(g,'output_tok_s'),0)} | {pc(med(g,'cache_hit_token_ratio'))} | "
                         f"{f(med(g,'tpot_p50'),2)} | {f(med(g,'tpot_p95'),2)} | {f(med(g,'e2e_p50'),0)} | {f(med(g,'e2e_p95'),0)} | "
                         f"{fails} | {delta('ttft_mean')} | {delta('ttft_p95')} |")
    lines.append('\n"vs RR": change against ours round-robin at the same workers and load; positive = slower (a loss).')
    lines.append('Hit rate: reused prompt tokens / prompt tokens (ours: gateway x_cluster.reused_tokens; '
                 'llama-server: usage.prompt_tokens_details.cached_tokens, which includes prompts restored from its RAM cache).')
    if failed: lines.append(f'\nRuns without an ok record: {failed}')
    note = ('\n\nDRY RUN on one Mac (Metal, 135M model, 1 worker per case): functional check only, NOT performance.\n'
            if c.dry else '\n')
    (c.out/'summary.md').write_text('\n'.join(lines)+note); print('\n'.join(lines)+note)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['estimate', 'preflight', 'build', 'validate', 'calibrate', 'run', 'summarize', 'all', 'pilot'])
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--requests', type=int, default=0, help='trace rows per run (default: sized so 60 s of load cannot exhaust it)')
    p.add_argument('--duration-s', type=float, default=0, help=f'steady load per run (default {DURATION_S}; dry run {DRY_DURATION_S}; GPU host >= {DURATION_S})')
    p.add_argument('--cases', default='AB', help='subset of cases, e.g. B')
    p.add_argument('--budget-gpu-hours', type=float, default=16.0)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--mode', choices=['full', '2gpu'], default='full', help='2gpu: only runs valid with 1 or 2 workers (see 2GPU MODE)')
    a = p.parse_args(); c = Cfg(a)
    stages = (['estimate', 'preflight', 'build', 'validate', 'calibrate', 'run', 'summarize'] if a.stage == 'all' else
              ['estimate', 'preflight', 'build', 'validate', 'calibrate', 'run', 'summarize', 'pilot_verdict'] if a.stage == 'pilot'
              else [a.stage])
    for s in stages:
        print(f'== {s}', flush=True)
        {'estimate': estimate, 'preflight': preflight, 'build': build, 'validate': validate, 'calibrate': calibrate,
         'pilot_verdict': pilot_verdict,
         'run': lambda c: run(c, a.resume), 'summarize': summarize}[s](c)
