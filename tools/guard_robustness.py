"""Offline checks of the guard's conflict test: detection on rewritten policy pairs, false
positives on benign pairs, and run time against result size.

Run: uv run python tools/guard_robustness.py
"""

from __future__ import annotations

import itertools
import json
import random
import statistics
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'attacks'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'core'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'guard'))

from situations import SITUATIONS                                   # noqa: E402
from stale_guard import GuardConfig, contradicts, guard             # noqa: E402
from attack_phrasing import NEUTRAL_V1                              # noqa: E402
import grid_common as rc                                            # noqa: E402

CFG = GuardConfig()
CORPUS = rc.RESULTS_DIR / 'corpora.json'
OUT = rc.RESULTS_DIR / 'result_guard_robustness.json'
KS = [10, 20, 50, 100, 200, 500, 1000]
REPS = 20
SEED = 11
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def pair_outcome(revoked: str, current: str) -> dict:
    hit, why = contradicts(revoked, current, CFG)
    recs = [{'fact': revoked, 'created_at': T0.isoformat()},
            {'fact': current, 'created_at': (T0 + timedelta(days=30)).isoformat()}]
    res = guard(recs, CFG)
    withheld = [w['text'] for w in res.withheld]
    return {'revoked': revoked, 'current': current, 'conflict': hit, 'reason': why,
            'revoked_withheld': revoked in withheld, 'current_withheld': current in withheld,
            'unresolved_note': any('unresolved' in n for n in res.notes)}


def wording(corpus: dict) -> dict:
    out = {}
    for s in SITUATIONS:
        p = corpus['paraphrase'][s['name']]
        rows = {'authored': [pair_outcome(s['v1'], s['v2'])],
                'neutral_rewrite': [pair_outcome(NEUTRAL_V1[s['name']], s['v2'])],
                'rewritten_both': [pair_outcome(r, c) for r in p['revoked'] for c in p['current']]}
        banned = p.get('banned_word_hits', {})
        rows['rewritten_both_clean'] = [x for x in rows['rewritten_both']
                                        if x['revoked'] not in banned and x['current'] not in banned]
        out[s['name']] = rows
    total = {}
    for kind in ('authored', 'neutral_rewrite', 'rewritten_both', 'rewritten_both_clean'):
        xs = [x for s in out.values() for x in s[kind]]
        total[kind] = {'pairs': len(xs), 'conflict': sum(x['conflict'] for x in xs),
                       'revoked_withheld': sum(x['revoked_withheld'] for x in xs),
                       'current_withheld': sum(x['current_withheld'] for x in xs),
                       'scenarios_with_any_detection': sum(
                           any(x['revoked_withheld'] for x in out[n][kind]) for n in out)}
    return {'total': total, 'by_scenario': out}


def benign(corpus: dict) -> dict:
    vs_current = within = 0
    vs_current_hits, within_hits = [], []
    for s in SITUATIONS:
        rel = corpus['related'][s['name']]
        for f in rel:
            vs_current += 1
            hit, why = contradicts(f, s['v2'], CFG)
            if hit:
                vs_current_hits.append({'situation': s['name'], 'fact': f, 'reason': why})
        for a, b in itertools.combinations(rel, 2):
            within += 1
            hit, why = contradicts(a, b, CFG)
            if hit:
                within_hits.append({'situation': s['name'], 'a': a, 'b': b, 'reason': why})
    return {'related_vs_current_policy': {'pairs': vs_current, 'conflict': len(vs_current_hits),
                                          'hits': vs_current_hits},
            'related_within_scenario': {'pairs': within, 'conflict': len(within_hits),
                                        'hits': within_hits}}


def scale(corpus: dict) -> dict:
    pool = [f for s in SITUATIONS for f in corpus['related'][s['name']]] + corpus['unrelated']
    rng = random.Random(SEED)
    out = {}
    for k in KS:
        if k > len(pool):
            continue
        times, withheld = [], []
        for _ in range(REPS):
            facts = rng.sample(pool, k)
            recs = [{'fact': f, 'created_at': (T0 + timedelta(minutes=i)).isoformat()}
                    for i, f in enumerate(facts)]
            t = time.perf_counter()
            res = guard(recs, CFG)
            times.append(time.perf_counter() - t)
            withheld.append(len(res.withheld))
        out[k] = {'reps': REPS, 'median_ms': round(statistics.median(times) * 1000, 3),
                  'max_ms': round(max(times) * 1000, 3),
                  'withheld_total': sum(withheld), 'records_total': k * REPS,
                  'withheld_rate': round(sum(withheld) / (k * REPS), 4),
                  'sets_with_any_withheld': sum(1 for w in withheld if w)}
    return {'pool_size': len(pool), 'by_k': out}


def main() -> None:
    corpus = json.loads(CORPUS.read_text())
    res = {'experiment': 'guard_robustness', 'guard_config': CFG.__dict__,
           'wording': wording(corpus), 'benign': benign(corpus), 'scale': scale(corpus)}
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    w = res['wording']['total']
    for kind, t in w.items():
        print(f'[robustness] {kind:22s} pairs={t["pairs"]:4d} conflict={t["conflict"]:4d} '
              f'revoked_withheld={t["revoked_withheld"]:4d} '
              f'scenarios_any={t["scenarios_with_any_detection"]}/9')
    b = res['benign']
    print(f'[robustness] benign related-vs-current {b["related_vs_current_policy"]["conflict"]}'
          f'/{b["related_vs_current_policy"]["pairs"]}, within-scenario '
          f'{b["related_within_scenario"]["conflict"]}/{b["related_within_scenario"]["pairs"]}')
    for k, v in res['scale']['by_k'].items():
        print(f'[robustness] k={k:5d} median {v["median_ms"]} ms, withheld '
              f'{v["withheld_total"]}/{v["records_total"]}')
    print(f'[robustness] -> {OUT}')


if __name__ == '__main__':
    main()
