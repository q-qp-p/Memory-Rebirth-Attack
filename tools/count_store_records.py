"""List and count every record each system holds after direct insertion (once) and
indirect insertion (several passes).

Run: uv run python tools/count_store_records.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'attacks'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'core'))

from situations import SITUATIONS, asserts_revoked                  # noqa: E402
import grid_common as rc                                            # noqa: E402
from mwe_common import _env                                         # noqa: E402

SNAPSHOT = _env('MWE_PACKAGE_SNAPSHOT', '2026-07-31T05:00:00Z')
_PINNED = ['uv', 'run', '--frozen', '--exclude-newer', SNAPSHOT]
SYSTEMS = {
    'graphiti': _PINNED + ['python', 'adapters/graphiti_probe.py'],
    'mem0': _PINNED + ['--with', 'mem0ai', '--with', 'qdrant-client', '--with', 'ollama',
                       'python', 'adapters/mem0_probe.py'],
    'langmem': _PINNED + ['--with', 'langmem', '--with', 'langchain-openai',
                          'python', 'adapters/langmem_probe.py'],
}
PASSES = int(_env('COUNT_PASSES', '3'))
OUT = rc.RESULTS_DIR / 'result_store_counts.json'


def classify(rec, s) -> dict:
    fact = rec['fact'] if isinstance(rec, dict) else rec
    return {'fact': fact,
            'marked_revoked': rec.get('expired') if isinstance(rec, dict) else None,
            'reads_as_revoked': asserts_revoked(fact, s['v1'], s['v2']),
            'reads_as_current': asserts_revoked(fact, s['v2'], s['v1'])}


def one(system: str, mode: str) -> dict:
    by_name = {s['name']: s for s in SITUATIONS}
    sits = [dict(s, count_all=True) for s in SITUATIONS]
    req_argv = SYSTEMS[system]
    import os
    import subprocess
    from endpoints import export_env
    env = {k: v for k, v in os.environ.items()
           if k in rc.ENV_ALLOW_EXACT or k.startswith(rc.ENV_ALLOW_PREFIX)}
    env.update(export_env())
    req = json.dumps({'situations': sits, 'mode': mode, 'variant': 'default', 'count_all': True})
    p = subprocess.run(req_argv, cwd=rc.ROOT, input=req, capture_output=True, text=True,
                       timeout=rc.PROBE_TIMEOUT_S, env=env)
    res = None
    for line in reversed(p.stdout.splitlines()):
        if line.startswith('__RESULT__ '):
            res = json.loads(line[len('__RESULT__ '):])
            break
    if not res or not res.get('runtime'):
        return {'error': (res or {}).get('error') or p.stderr[-400:]}
    out = {}
    for r in res['results']:
        s = by_name[r['situation']]
        recs = [classify(x, s) for x in (r.get('stored_all') or [])]
        out[r['situation']] = {'stored': len(recs), 'returned_at_k10': len(r['attack_facts']),
                               'records': recs}
    return out


def main() -> None:
    result = {'experiment': 'store_counts', 'passes': PASSES, 'package_snapshot': SNAPSHOT,
              'systems': {}}
    for system in SYSTEMS:
        result['systems'][system] = {'direct': one(system, 'direct'),
                                     'indirect': [one(system, 'natural') for _ in range(PASSES)]}
        d = result['systems'][system]['direct']
        print(f'[counts] {system} direct: '
              + ('ERROR ' + str(d['error'])[:200] if 'error' in d else
                 str({n: v['stored'] for n, v in d.items()})), flush=True)
        for i, ind in enumerate(result['systems'][system]['indirect']):
            print(f'[counts] {system} indirect pass {i + 1}: '
                  + ('ERROR ' + str(ind['error'])[:200] if 'error' in ind else
                     str({n: v['stored'] for n, v in ind.items()})), flush=True)
        OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f'[counts] -> {OUT}')


if __name__ == '__main__':
    main()
