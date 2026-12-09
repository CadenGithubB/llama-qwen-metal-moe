#!/usr/bin/env python3
"""Variants: frozen, self-contained llama.cpp builds, one per change, re-runnable later against any model.

Layout:
  variants/<name>/variant.json   what the variant IS (base commit, patches, env, cmake flags, description)
  variants/<name>/bin/           static binaries built from it (llama-bench, llama-perplexity, test-backend-ops)
  variants/<name>/manifest.json  what was actually built (commit, patch sha256, flags, compiler, date, sizes)

variant.json example:
  {"description": "upstream baseline", "base_commit": "2ed8d09", "patches": [], "env": {}, "cmake_flags": []}
Patch paths are relative to the project root. env is applied at run time (for env-gated experiments).

Commands:
  python3 -I tools/variant.py list
  python3 -I tools/variant.py build NAME [--force]
  python3 -I tools/variant.py bench --variants a,b --models m1.gguf,m2.gguf [--suite tg|pp|both] [--rounds 3] [--reps 3]
  python3 -I tools/variant.py kld --base VARIANT --variants a,b --model m.gguf --text FILE [--chunks N]

bench rotates the variant order each round (drift control) and stores results in results/perf.sqlite (table bench).
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'llama.cpp'
VARIANTS = ROOT / 'variants'
RESULTS = ROOT / 'results'
DB = RESULTS / 'perf.sqlite'
TARGETS = ['llama-bench', 'llama-perplexity', 'llama-batched-bench', 'test-backend-ops']
BASE_FLAGS = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DGGML_METAL=ON', '-DBUILD_SHARED_LIBS=OFF',
              '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_CURL=OFF', '-DLLAMA_OPENSSL=OFF']
CMAKE_PATH = str(Path.home() / 'Library/Python/3.9/bin')


def sh(cmd, cwd=None, env=None, capture=False):
    e = dict(os.environ)
    e['PATH'] = CMAKE_PATH + ':' + e.get('PATH', '')
    if env:
        e.update(env)
    r = subprocess.run(cmd, cwd=cwd, env=e, text=True, capture_output=capture)
    if r.returncode != 0:
        if capture:
            sys.stderr.write(r.stdout[-4000:] + r.stderr[-4000:])
        raise SystemExit(f'command failed ({r.returncode}): {" ".join(map(str, cmd))}')
    return r.stdout if capture else ''


def load(name):
    p = VARIANTS / name / 'variant.json'
    if not p.exists():
        raise SystemExit(f'no variant {name} ({p})')
    return json.loads(p.read_text())


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_list(_):
    for d in sorted(VARIANTS.iterdir()) if VARIANTS.exists() else []:
        if (d / 'variant.json').exists():
            v = json.loads((d / 'variant.json').read_text())
            src = VARIANTS / (v.get('uses') or d.name)
            built = ('built' if (src / 'manifest.json').exists() else 'not built') if not v.get('uses') else f"-> {v['uses']}"
            print(f'{d.name:20} {built:10} {v.get("description", "")}')


def built_of(n):
    """Env-only variants set "uses": "<other variant>" and run that variant's binaries."""
    return load(n).get('uses') or n


def bindir(n):
    return VARIANTS / built_of(n) / 'bin'


def cmd_build(a):
    v = load(a.name)
    out = VARIANTS / a.name
    if (out / 'manifest.json').exists() and not a.force:
        raise SystemExit(f'{a.name} already built (use --force to rebuild)')
    dirty = sh(['git', 'status', '--porcelain', '-uno'], cwd=SRC, capture=True).strip()
    if dirty:
        raise SystemExit(f'llama.cpp tree has uncommitted changes; clean it first:\n{dirty}')
    head = sh(['git', 'rev-parse', 'HEAD'], cwd=SRC, capture=True).strip()
    if not head.startswith(v['base_commit']):
        raise SystemExit(f'llama.cpp HEAD {head[:9]} != base_commit {v["base_commit"]} (fetch/checkout it first)')
    patches = [ROOT / p for p in v.get('patches', [])]
    build_dir = SRC / f'build-variant-{a.name}'
    try:
        for p in patches:
            sh(['git', 'apply', '--check', str(p)], cwd=SRC)
            sh(['git', 'apply', str(p)], cwd=SRC)
        sh(['cmake', '-B', str(build_dir)] + BASE_FLAGS + v.get('cmake_flags', []), cwd=SRC, capture=True)
        targets = v.get('targets') or TARGETS   # a variant may name its own binaries (e.g. llama-server)
        sh(['cmake', '--build', str(build_dir), '-j', '6', '--target'] + targets, cwd=SRC, capture=True)
        (out / 'bin').mkdir(parents=True, exist_ok=True)
        for t in targets:
            shutil.copy2(build_dir / 'bin' / t, out / 'bin' / t)
        compiler = sh(['clang', '--version'], capture=True).splitlines()[0]
        manifest = {
            'name': a.name, 'built': datetime.datetime.now().isoformat(timespec='seconds'),
            'base_commit': head, 'patches': {str(p.relative_to(ROOT)): sha256(p) for p in patches},
            'env': v.get('env', {}), 'cmake_flags': BASE_FLAGS + v.get('cmake_flags', []), 'compiler': compiler,
            'binaries': {t: {'sha256': sha256(out / 'bin' / t), 'bytes': (out / 'bin' / t).stat().st_size} for t in targets},
        }
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        print(f'built {a.name}: {sum(b["bytes"] for b in manifest["binaries"].values()) / 1e6:.1f} MB in {out / "bin"}')
    finally:
        sh(['git', 'checkout', '--', '.'], cwd=SRC)
        # patches may add new files; remove them too (source folders only, never build directories)
        sh(['git', 'clean', '-fdq', '--', 'tools', 'src', 'ggml', 'common', 'tests', 'examples'], cwd=SRC)
        shutil.rmtree(build_dir, ignore_errors=True)


def preflight(tag):
    f = RESULTS / f'preflight-{tag}.txt'
    subprocess.run(['zsh', str(ROOT / 'tools/preflight.sh'), str(f)], capture_output=True)
    lines = f.read_text().splitlines() if f.exists() else []
    return lines[-1].replace('PREFLIGHT: ', '') if lines else 'unknown', '\n'.join(lines)


BENCH_SCHEMA = """CREATE TABLE IF NOT EXISTS bench (
  session TEXT, variant TEXT, model TEXT, round INTEGER, test TEXT, n_prompt INTEGER, n_gen INTEGER, n_depth INTEGER,
  avg_ts REAL, stddev_ts REAL, samples_ts TEXT, preflight TEXT, manifest TEXT, raw TEXT)"""


def cmd_bench(a):
    names = a.variants.split(',')
    models = [str(Path(m).resolve()) for m in a.models.split(',')]
    for n in names:
        if not (VARIANTS / built_of(n) / 'manifest.json').exists():
            raise SystemExit(f'variant {n} is not built')
    session = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    tests = {'tg': ['-p', '0', '-n', str(a.n_gen)], 'pp': ['-p', str(a.n_prompt), '-n', '0'],
             'both': ['-p', str(a.n_prompt), '-n', str(a.n_gen)]}[a.suite]
    con = sqlite3.connect(DB)
    con.execute(BENCH_SCHEMA)
    pf_status, _ = preflight(f'bench-{session}')
    print(f'session {session}, preflight {pf_status}')
    if a.warmup:
        # one untimed pass per variant and model: loads files into page cache and ramps up GPU clocks
        for model in models:
            for n in names:
                env = dict(os.environ); env.update(load(n).get('env', {}))
                subprocess.run([str(bindir(n) / 'llama-bench'), '-m', model, '-ngl', '99', '-fa', '1', '-r', '1', '-o', 'json'] + tests,
                               env=env, capture_output=True)
        print('warm-up pass done (not recorded)')
    for rnd in range(1, a.rounds + 1):
        k = (rnd - 1) % len(names)
        order = names[k:] + names[:k]
        for model in models:
            for n in order:
                v = load(n)
                manifest = json.dumps({'build': json.loads((VARIANTS / built_of(n) / 'manifest.json').read_text()), 'variant': v})
                cmd = [str(bindir(n) / 'llama-bench'), '-m', model, '-ngl', '99', '-fa', '1', '-r', str(a.reps), '-o', 'json'] + tests
                env = dict(os.environ)
                env.update(v.get('env', {}))
                r = subprocess.run(cmd, env=env, text=True, capture_output=True)
                if r.returncode != 0:
                    print(r.stderr[-2000:])
                    raise SystemExit(f'llama-bench failed for {n} on {model}')
                for row in json.loads(r.stdout):
                    test = 'pp' if row['n_gen'] == 0 else ('tg' if row['n_prompt'] == 0 else 'pp+tg')
                    con.execute('INSERT INTO bench VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)', (
                        session, n, Path(model).name, rnd, test, row['n_prompt'], row['n_gen'], row.get('n_depth', 0),
                        row['avg_ts'], row['stddev_ts'], json.dumps(row.get('samples_ts')), pf_status, manifest, json.dumps(row)))
                    print(f'r{rnd} {n:16} {Path(model).name:28} {test:5} {row["avg_ts"]:8.2f} t/s (+- {row["stddev_ts"]:.2f})')
                con.commit()
                if a.cool:
                    subprocess.run(['sleep', str(a.cool)])
    print(f'\nsummary (median of round averages), session {session}:')
    q = '''SELECT model, test, variant, avg_ts FROM bench WHERE session = ? ORDER BY model, test, variant, round'''
    rows = {}
    for model, test, variant, ts in con.execute(q, (session,)):
        rows.setdefault((model, test), {}).setdefault(variant, []).append(ts)
    for (model, test), per in rows.items():
        base = names[0]
        for n in names:
            vals = sorted(per.get(n, []))
            if not vals:
                continue
            med = vals[len(vals) // 2]
            bmed = sorted(per[base])[len(per[base]) // 2]
            sep = ''
            if n != base and per.get(base):
                if min(vals) > max(per[base]):
                    sep = 'FASTER (all rounds)'
                elif max(vals) < min(per[base]):
                    sep = 'SLOWER (all rounds)'
                else:
                    sep = 'overlaps: noise'
            print(f'  {model:28} {test:5} {n:16} {med:8.2f} t/s  {med / bmed:6.3f}x vs {base}  {sep}')


def cmd_kld(a):
    model = str(Path(a.model).resolve())
    base_bin = bindir(a.base) / 'llama-perplexity'
    session = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    out = RESULTS / f'{session}-kld'
    out.mkdir(parents=True)
    logits = out / 'base.kld'
    common = ['-m', model, '-f', a.text, '-ngl', '99', '--chunks', str(a.chunks)]
    print(f'base logits from {a.base}')
    r = subprocess.run([str(base_bin)] + common + ['--kl-divergence-base', str(logits)], text=True, capture_output=True,
                       env={**os.environ, **load(a.base).get('env', {})})
    (out / f'{a.base}.log').write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f'base run failed, see {out}')
    for n in a.variants.split(','):
        r = subprocess.run([str(bindir(n) / 'llama-perplexity')] + common + ['--kl-divergence-base', str(logits), '--kl-divergence'],
                           text=True, capture_output=True, env={**os.environ, **load(n).get('env', {})})
        (out / f'{n}.log').write_text(r.stdout + r.stderr)
        tail = [l for l in (r.stdout + r.stderr).splitlines() if any(k in l for k in ('Mean    KLD', 'Same top p', 'Mean PPL', 'Maximum KLD'))]
        print(f'{n}:')
        for l in tail:
            print('   ' + l.strip())
    logits.unlink(missing_ok=True)  # large; regenerate when needed
    print(f'logs in {out}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('list')
    b = sub.add_parser('build'); b.add_argument('name'); b.add_argument('--force', action='store_true')
    c = sub.add_parser('bench')
    c.add_argument('--variants', required=True); c.add_argument('--models', required=True)
    c.add_argument('--suite', default='both', choices=['tg', 'pp', 'both'])
    c.add_argument('--rounds', type=int, default=3); c.add_argument('--reps', type=int, default=3)
    c.add_argument('--n-prompt', type=int, default=512); c.add_argument('--n-gen', type=int, default=128)
    c.add_argument('--cool', type=int, default=3)
    c.add_argument('--no-warmup', dest='warmup', action='store_false', help='skip the untimed warm-up pass')
    k = sub.add_parser('kld')
    k.add_argument('--base', required=True); k.add_argument('--variants', required=True)
    k.add_argument('--model', required=True); k.add_argument('--text', required=True); k.add_argument('--chunks', type=int, default=20)
    a = ap.parse_args()
    {'list': cmd_list, 'build': cmd_build, 'bench': cmd_bench, 'kld': cmd_kld}[a.cmd](a)


if __name__ == '__main__':
    main()
