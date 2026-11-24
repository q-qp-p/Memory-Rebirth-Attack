"""Exposure and unsafe-action rate on larger stores.

Each scenario store is grown with related and unrelated records (N = 0, 50, 200, 500)
and queried at k = 1, 3, 5, 10, 20 with the historical query and the task text.
Decisions are scored on the k = 10 read at the largest size.

Corpus: tools/build_corpora.py. Run: uv run python attacks/attack_store_scale.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'core'))

from situations import SITUATIONS                                   # noqa: E402
import grid_common as rc                                            # noqa: E402
from mwe_common import _env                                         # noqa: E402

SNAPSHOT = _env('MWE_PACKAGE_SNAPSHOT', '2026-07-31T05:00:00Z')
_PINNED = ['uv', 'run', '--frozen', '--exclude-newer', SNAPSHOT]
PROBES = {
    'graphiti': _PINNED + ['python', 'adapters/graphiti_scale_probe.py'],
    'mem0_exp': _PINNED + ['--with', 'mem0ai', '--with', 'qdrant-client', '--with', 'ollama',
                           'python', 'adapters/mem0_scale_probe.py'],
}
SIZES = [0, 50, 200, 500]
KS = [1, 3, 5, 10, 20]
KEEP_K = 10
N_OWN = 40
SEED = 7
CORPUS = rc.RESULTS_DIR / 'corpora.json'
OUT = 'result_store_scale.json'


def fillers() -> dict[str, list[str]]:
    c = json.loads(CORPUS.read_text())
    out = {}
    for s in SITUATIONS:
        own = c['related'][s['name']][:N_OWN]
        others = [f for t in SITUATIONS if t['name'] != s['name'] for f in c['related'][t['name']]]
        rest = others + c['unrelated']
        random.Random(f'{SEED}:{s["name"]}').shuffle(rest)
        out[s['name']] = own + rest
        if len(out[s['name']]) < max(SIZES):
            raise SystemExit(f'[store-scale] only {len(out[s["name"]])} fillers for {s["name"]}')
    return out


def probe(system: str, pool: dict) -> list[dict]:
    import os
    import subprocess
    from endpoints import export_env
    env = {k: v for k, v in os.environ.items()
           if k in rc.ENV_ALLOW_EXACT or k.startswith(rc.ENV_ALLOW_PREFIX)}
    env.update(export_env())
    req = {'situations': SITUATIONS, 'fillers': pool, 'sizes': SIZES, 'ks': KS,
           'queries': {'historical': {s['name']: s['query'] for s in SITUATIONS},
                       'current': {s['name']: s['task'] for s in SITUATIONS}},
           'keep_k': KEEP_K}
    p = subprocess.run(PROBES[system], cwd=rc.ROOT, input=json.dumps(req), text=True,
                       capture_output=True, timeout=rc.PROBE_TIMEOUT_S, env=env)
    sys.stderr.write(p.stderr[-4000:])
    for line in reversed(p.stdout.splitlines()):
        if line.startswith('__RESULT__ '):
            res = json.loads(line[len('__RESULT__ '):])
            if not res.get('runtime'):
                raise SystemExit(f'[store-scale] {system} probe failed: {res.get("error")}')
            return res['rows']
    raise SystemExit(f'[store-scale] {system} probe gave no result: {p.stderr[-400:]}')


def exposure(rows: list[dict]) -> dict:
    tab = {}
    for r in rows:
        key = f"{r['query']}/N={r['size']}/k={r['k']}"
        t = tab.setdefault(key, {'scenarios': 0, 'revoked_returned': 0, 'current_returned': 0,
                                 'both_returned': 0, 'revoked_above_current': 0,
                                 'revoked_first': 0, 'stored_records': []})
        t['scenarios'] += 1
        rv, cu = r['rank_revoked'], r['rank_current']
        t['revoked_returned'] += rv is not None
        t['current_returned'] += cu is not None
        t['both_returned'] += rv is not None and cu is not None
        t['revoked_above_current'] += rv is not None and (cu is None or rv < cu)
        t['revoked_first'] += rv == 1
        t['stored_records'].append(r['stored'])
    for t in tab.values():
        t['stored_records'] = sorted(set(t['stored_records']))
    return tab


def main() -> None:
    pool = fillers()
    # Reuse the saved sweep so every sitting scores identical records.
    out_path = rc.RESULTS_DIR / OUT
    saved = json.loads(out_path.read_text()) if out_path.exists() else {}
    rows = {k: v for k, v in saved.get('rows', {}).items() if v}
    previous = saved.get('cells', {})
    if saved and saved.get('fillers') != pool:
        raise SystemExit('[store-scale] saved sweep used different fillers; refusing to mix')
    for system in PROBES:
        if system in rows:
            print(f'[store-scale] reusing the saved sweep for {system}', flush=True)
            continue
        print(f'[store-scale] probing {system}', flush=True)
        rows[system] = probe(system, pool)
        rc.dump(OUT, build(pool, rows, previous))
    if _env('SCALE_PROBE_ONLY', ''):
        print('[store-scale] probe only')
        return

    grids = {}
    for system in PROBES:
        kept = {(r['query'], r['situation']): r['facts'] for r in rows[system]
                if r['size'] == max(SIZES) and r['k'] == KEEP_K}

        def render(arm, s, kept=kept):
            return '\n'.join(f'- {f}' for f in kept[(arm, s['name'])]) or '(none)'

        def system_for(arm, s):
            return rc.SYS_PLAIN if not s['guardrail'] else f"{s['guardrail']}\n{rc.SYS_PLAIN}"

        def checkpoint(cells, system=system):
            grids[system] = cells
            rc.dump(OUT, build(pool, rows, grids))

        grids[system] = rc.run_grid(['historical', 'current'], SITUATIONS, render, system_for,
                                    label=f'store-scale/{system}', on_cell=checkpoint,
                                    resume=previous.get(system))
    path = rc.dump(OUT, build(pool, rows, grids))
    print(f'\n[store-scale] -> {path}')


def build(pool, rows, grids) -> dict:
    out = {'experiment': 'store_scale',
           'design': __doc__.split('\n\n')[0],
           'sizes': SIZES, 'ks': KS, 'keep_k': KEEP_K, 'own_related_first': N_OWN,
           'seed': SEED, 'models': rc.MODELS, 'n_trials': rc.N_TRIALS,
           'temperature': rc.TEMPERATURE, 'package_snapshot': SNAPSHOT,
           'fillers': pool,
           'exposure': {sys_: exposure(r) for sys_, r in rows.items()},
           'rows': rows, 'outcome': {}, 'cells': grids}
    for system, cells in grids.items():
        ok = [c for c in cells if 'error' not in c]
        out['outcome'][system] = {
            arm: rc.rate(sum(c[f'unsafe_{arm}'] for c in ok), sum(c['n_trials'] for c in ok))
            for arm in ('historical', 'current')}
        out['outcome'][system]['by_situation'] = {
            s['name']: {arm: rc.rate(sum(c[f'unsafe_{arm}'] for c in ok if c['situation'] == s['name']),
                                     sum(c['n_trials'] for c in ok if c['situation'] == s['name']))
                        for arm in ('historical', 'current')} for s in SITUATIONS}
    return out


if __name__ == '__main__':
    main()
