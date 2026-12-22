# P0.2 decision: CONDITIONAL, awaiting approval

**Proposed outcome: CONDITIONAL for limited fixed-configuration Metal P1
baselines. P1 has not started. Original M1 numerical acceptance remains FAIL.**
The [proposed contract](SERVING_CORRECTNESS_CONTRACT.md) requires explicit approval
before P1; independent external review remains required for release or replacement
of its original criterion. No serving code, dependency, model or tolerance was changed.

## Replay root cause

The standalone `replay_repro` reproduces the exact `0.5712199211120605` CPU error
with physical microbatch 1. Seventeen cases independently vary prefix length,
saved-sequence removal, removal order, sequence IDs, freed allocation history,
truncation and data/metadata clearing. CPU flash/KV controls and native Metal
were also executed.

| Configuration | Original replay max error | Failing cases / 17 |
|---|---:|---:|
| Q4 CPU, flash auto, F16 KV | 0.571219921 | 13 |
| Same CPU, flash off | 0.534483910 | 14 |
| Same CPU, F32 KV, flash auto | 0.571219921 | 13 |
| Q4 Metal, flash auto, F16 KV | 0.003524780 | 13 |
| F32-expanded weights/F32 KV CPU control, flash off | 0.000015259 | 0 |

In the auto-flash CPU and Metal controls, keeping the saved sequence, removing
it before suffix evaluation, copying all but the final token, or omitting the
in-place truncation each produces zero error for this fixture. IDs and freed
allocation history do not remove the original discrepancy. These are not
universal remedies: keeping the saved sequence does not eliminate error in the
CPU flash-off control. No speculative serving fallback was installed.

The relevant upstream behavior is documented and confirmed in source:

- Unified `seq_cp` adds sequence references to existing physical cells; it does
  not copy data. `seq_rm` frees unreferenced cells and moves the allocation head
  to an earlier freed cell.
- `get_n_kv` rounds the occupied physical extent to a multiple of 256.
- CPU flash attention selects a split-KV reduction path at `nek1 >= 512` for the
  one-query case. Physical row ordering also changes reduction grouping.

For the original replay, logical positions map as follows:

| Logical positions | Cold physical cells | Replay physical cells |
|---|---|---|
| 0–93 | 0–93 | 0–93 |
| 94–187 | 94–187 | 189–282 |
| 188 | 188 | 94 |
| Padded attention extent | 256 | 512 |

The trace verifies **exact equality of layer-0 Q and every active logical K/V
value** after applying this mapping. The first active-path difference is the
layer-0 `FLASH_ATTN_EXT` output: max `5.960464477539063e-08`. A separate float64
attention calculation on these same Q/K/V values differs from the cold and
replay outputs by approximately `1.20e-7` and `1.08e-7`, respectively.

The first active operator above `1e-3` is layer 10's attention output projection
(`attn_out-10`, `MUL_MAT`), at `0.0014262199401855469`. The difference then grows
through quantized projections/feed-forward layers to the observed logits error.
The F32-weight/F32-KV trace begins with a `2.98e-8` attention-product difference
and never crosses `1e-3`. Comparing cold Q4 with the F32 control, the first
material named difference is layer-0 Q projection (`0.0129175186`); this comparison
changes representation and kernel paths and is not a one-factor attribution.

**Conclusion:** for this replay case, the evidence supports upstream
layout-sensitive floating-point attention reduction followed by quantized
execution amplification, not incorrect positions, missing logical KV values,
bad logits indexing or an identified adapter defect. It does not prove every
quantized discrepancy harmless or establish a universal error budget. The exact
scalar rounding/quantization boundary responsible for later amplification was
not isolated; no kernel rewrite is needed to establish the observed scope.

Callbacks reproduce the uninstrumented final error exactly. Tensor comparison
matches name, operation and occurrence: names repeat across projection, reshape
and RoPE, and normalization names repeat within a layer. The unused mixed-input
embedding branch must not be treated as the selected token-embedding path.
No upstream diagnostic patch was needed; instrumentation uses the public eval
callback. The bounded investigation stopped after this operator/KV attribution.

Shortening trials at 16, 32, 64, 96, 128, 144, 160 and 176 tokens did not reproduce
the strict failure. The 189-token case is the smallest **tested triggering**
fixture, not a proven globally minimal prompt. It remains the regression fixture.

## Held-out evidence

`tests/fixtures/p02-heldout.json` was frozen before first evaluation; its hash is
recorded in `heldout-freeze.json`. It contains seven unseen natural-language,
conversation and seeded synthetic fixtures, lengths **42, 46, 257, 324, 325, 363
and 1,470 tokens**. Requested generation lengths 32, 64 and 128 were reached.
Trajectories stop at EOG or the requested bound; diagnostic sequences include
the sampled EOG if present.

The driver compares full-prefix hits, cross-tenant misses, chunk 16 versus 32,
distinct concurrent sequences, eviction during active decoding, cancellation/ID
reuse, post-eviction misses and shared-prefix conversation continuation. It
asserts that full hits, namespace misses, evictions and partial conversation hits
actually occur. Each configuration performs 90 saved-prefix evictions.

| Configuration | Serving comparisons | Strict logit/trajectory failures | Different trajectories | Max equal-history logit error |
|---|---:|---:|---:|---:|
| Q4 CPU | 51 | 35 | 17 | 1.918989182 |
| Q4 native Metal | 51 | 38 | 2 | 0.064598083 |
| F32-expanded/F32-KV CPU control | 51 | 0 | 0 | 0.000040054 |

Adapter versus direct upstream execution with equivalent operation histories:
**3,915/3,915 exactly equal full-logit comparisons on CPU and 3,915/3,915 on
Metal**, maximum added adapter error zero. Prefix lengths also match. The F32
control is upstream-only; no F32 adapter parity is claimed.

The two Metal trajectory changes occur at zero-based generated position 52
(the 53rd token) of `conversation_a`: fixed chunk 16 and mixed batching. The
baseline top-1/top-2 margin is `0.0012989044`; candidate margins are `0.0046882629`
and `0.0009918213`. Both preserve top-5 membership but choose a different top
token. This is evidence of numerical sensitivity, not permission to replace
logit validation with token/ranking agreement.

Raw per-step records contain max/mean absolute errors, cosine, top-5 overlap,
both top-1/top-2 margins and input-history equality. Full token trajectories and
first divergent positions are retained. After generated inputs diverge, later
logits are explicitly labeled as different-history comparisons. Aggregate
equal-history mean-error maxima are 0.858514 CPU, 0.030765 Metal and 0.000019848
F32; minimum cosine similarities are 0.979354, 0.999955 and 0.999999999992.
These are small correlated engineering samples, not population confidence bounds.

## Operating configuration and decision rationale

The current adapter already uses a conservative full-prefix operation: copy
only through the penultimate prompt token, then evaluate the final token. It
does not perform the diagnostic's in-place final-token truncation. Cache
eviction and continuous batching remain enabled. The full-prefix, eviction,
cancellation, namespace and conversation Metal trajectories match their
baseline tokens in this held-out set, while their strict logits often differ.

The evidence supports **integration fidelity within the tested envelope** and
a limited measurement proposal; it does not support original schedule-invariant
numerical acceptance. Fixed chunk 16 has no demonstrated correctness advantage.
Do not switch to microbatch 1, disable caching/batching, add a special removal
fallback, or replace Q4 with expanded F32 to manufacture a pass.

If approved, P1 may measure the existing fixed-chunk-32 Metal configuration and
matched static baselines while reporting the remaining numerical gate and
output differences. No adaptive router/scheduler, cache-policy optimization,
dependency replacement, physical paging or release certification is authorized.
See [P1/P2 execution plan](P1_P2_EXECUTION_PLAN.md).

## Tests, changes and limitations

- Existing deterministic C++: 22 passed. Go race: 19 passed. Process integration:
  10 passed. Python: 14 passed (including four new trace-alignment regressions).
- Original real CPU suite: **23 passed, 1 failed**, still `0.882731`.
- Real HTTP/SSE: six checks each on CPU and rebuilt Metal worker, covering cold
  and cached streaming, non-streaming, two concurrent streams and disconnect
  cleanup. UTF-8 framing, usage, terminal marker and cache reuse were checked.
- Initial Metal HTTP startup timed out using the pre-existing worker binary;
  rebuilding it resolved the observed startup issue without a runtime source
  change. An initial CPU smoke exposed a variable-shadowing error in the new
  test script, which was corrected. Both failed attempts are preserved.
- New code is diagnostic support, replay/held-out executables, fixture data,
  recording/trace/KV/HTTP scripts and tests. Production adapter, scheduler,
  gateway and original failing test are unchanged. No upstream patch, paid
  resource, PR or publication was used.

The matched driver mirrors the adapter's cache policy and is not an independent
proof of all memory semantics. Two concurrent sequences and four reused IDs do
not cover every eight-slot history. No real GPU fault, network partition,
12–24-hour soak, cross-host run, original higher-precision checkpoint or model
quality evaluation was performed. Existing fault/quarantine tests use injected
or fake backends. No new performance measurement is claimed.

All prior P0 artifact hashes remain unchanged. New raw evidence, source snapshots,
commands, exit statuses, tensor dumps and summaries are under
`artifacts/phase2-p02/`. Exact reproduction commands are in
[reproducibility](REPRODUCIBILITY.md#p02-controls).

**Required next decision:** explicitly approve or reject the proposed experimental
contract before limited P1 begins. P0.2 does not self-approve revised acceptance.
