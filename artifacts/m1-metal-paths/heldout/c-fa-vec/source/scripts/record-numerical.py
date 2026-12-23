#!/usr/bin/env python3
"""Record a bounded P0.2 diagnostic command, preserving failed runs and sources."""
import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--timeout', type=int, default=1200)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command or not 1 <= a.timeout <= 14400:
        p.error('command and timeout 1..14400 required')
    out = ROOT / a.output
    out.mkdir(parents=True, exist_ok=False)
    inputs = {}
    for name in command:
        path = ROOT / name
        if path.is_file():
            inputs[name] = digest(path)
    sources = [*ROOT.glob('engine/tests/*'), ROOT/'engine/CMakeLists.txt',
               ROOT/'engine/src/backend/llama_backend.cpp', ROOT/'dependencies.json',
               pathlib.Path(__file__).resolve()]
    source_hashes = {}
    for source in sources:
        if not source.is_file():
            continue
        target = out/'source'/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        source_hashes[str(source.relative_to(ROOT))] = digest(source)
    cache = (ROOT / command[0]).parent/'CMakeCache.txt'
    if cache.exists():
        shutil.copyfile(cache, out/'CMakeCache.txt')
    manifest = dict(command=command, input_sha256=inputs, source_sha256=source_hashes,
                    started_unix=time.time(), timeout_seconds=a.timeout,
                    source_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
                    upstream_commit=subprocess.check_output(['git','-C','third_party/llama.cpp','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with (out/'results.jsonl').open('w') as stdout, (out/'stderr.log').open('w') as stderr:
        try:
            code = subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,timeout=a.timeout).returncode
        except subprocess.TimeoutExpired:
            code = 124
    manifest.update(exit_code=code,finished_unix=time.time())
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    try:
        rows = [json.loads(s) for s in (out/'results.jsonl').read_text().splitlines()]
        summaries = [r for r in rows if r.get('type') == 'summary']
        if len(summaries) != 1 or code not in (0,1):
            raise ValueError('missing summary or runtime error')
        summary = summaries[0]
        if code != int(summary['failures'] > 0):
            raise ValueError('exit code and summary disagree')
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary))
    except (ValueError,KeyError) as e:
        print('Incomplete/invalid experiment: '+str(e),file=sys.stderr)
        return 2
    return code


if __name__ == '__main__':
    sys.exit(main())
