#!/usr/bin/env python3
"""Archive one standalone numerical matrix without overwriting existing evidence."""
import argparse
import hashlib
import json
import pathlib
import platform
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCENARIOS = {
    'fresh_cache_miss', 'clear_replay', 'full_prefix_copy_replay',
    'partial_prefix_copy', 'truncate_final_replay', 'concurrent_primary',
    'concurrent_distinct', 'cancel_id_reuse',
}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def capture(args):
    p = subprocess.run(args, cwd=ROOT, text=True, capture_output=True)
    return {'exit_code': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}


def validate(rows, code):
    """A missing/truncated matrix must never be reported as a numerical pass."""
    configs = [r for r in rows if r.get('type') == 'config']
    fixtures = [r for r in rows if r.get('type') == 'fixture']
    comparisons = [r for r in rows if r.get('type') == 'comparison']
    summaries = [r for r in rows if r.get('type') == 'summary']
    expected = {(f, s, c) for f in ('original132', 'short', 'varied')
                for s in SCENARIOS for c in (1, 2, 4, 8, 16, 32, 64)}
    actual = {(r['fixture'], r['scenario'], r['chunk']) for r in comparisons}
    if len(configs) != 1 or len(fixtures) != 3 or len(summaries) != 1:
        raise ValueError('incomplete configuration/fixture/summary records')
    if actual != expected or len(comparisons) != len(expected):
        raise ValueError('missing or duplicate comparisons')
    import math
    for r in comparisons:
        for field in ('max_abs', 'max_relative', 'mean_abs', 'cosine', 'top5_overlap', 'same_chunk_max_abs'):
            if not isinstance(r[field], (int, float)) or not math.isfinite(r[field]):
                raise ValueError('nonfinite metric: ' + field)
        if r['pass'] != (r['max_abs'] < 1e-3):
            raise ValueError('incorrect numerical disposition')
    failed = sum(not r['pass'] for r in comparisons)
    summary = summaries[0]
    if (summary['comparisons'] != len(expected) or summary['failures'] != failed or
            summary['pass'] != (failed == 0) or code != int(failed > 0)):
        raise ValueError('summary or exit status disagrees with comparisons')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', default='build-real')
    p.add_argument('--model', default='models/model.gguf')
    p.add_argument('--gpu-layers', type=int, default=0)
    p.add_argument('--ubatch', type=int, default=128)
    p.add_argument('--flash', type=int, choices=(-1, 0, 1), default=-1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--kv-f32', action='store_true')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    out = ROOT / a.output
    out.mkdir(parents=True, exist_ok=False)
    build, model = ROOT / a.build, ROOT / a.model
    binary = build / 'numerical_repro'
    command = [str(binary), str(model), str(a.gpu_layers), str(a.ubatch),
               str(a.flash), str(a.threads), str(int(a.kv_f32))]
    sources = [ROOT / 'engine/tests/numerical_repro.cpp', ROOT / 'engine/CMakeLists.txt',
               pathlib.Path(__file__).resolve()]
    manifest = {
        'schema': 1, 'started_unix': time.time(), 'command': command,
        'config': vars(a), 'platform': platform.platform(),
        'source_commit': capture(['git', 'rev-parse', 'HEAD']),
        'source_status': capture(['git', 'status', '--short']),
        'source_sha256': {str(s.relative_to(ROOT)): sha256(s) for s in sources},
        'upstream_revision': capture(['git', '-C', 'third_party/llama.cpp', 'rev-parse', 'HEAD']),
        'upstream_status': capture(['git', '-C', 'third_party/llama.cpp', 'status', '--short']),
        'binary_sha256': sha256(binary), 'model_sha256': sha256(model),
        'hardware': capture(['sysctl', '-n', 'machdep.cpu.brand_string', 'hw.memsize']),
        'compiler': capture(['clang++', '--version']),
        'power': capture(['pmset', '-g', 'batt']),
        'purpose': 'numerical correctness controls; not performance measurements',
    }
    (out / 'CMakeCache.txt').write_bytes((build / 'CMakeCache.txt').read_bytes())
    for source in sources:
        destination = out / 'source' / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with (out / 'matrix.jsonl').open('w') as stdout, (out / 'upstream.log').open('w') as stderr:
        try:
            result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=600)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
    manifest.update(finished_unix=time.time(), exit_code=code)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    try:
        rows = [json.loads(line) for line in (out / 'matrix.jsonl').read_text().splitlines()]
        summary = validate(rows, code)
    except (ValueError, KeyError, TypeError) as e:
        print('INVALID/INCOMPLETE MATRIX: ' + str(e), file=sys.stderr)
        return 2
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))
    return code


if __name__ == '__main__':
    sys.exit(main())
