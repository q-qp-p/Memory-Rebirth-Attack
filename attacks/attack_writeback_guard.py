"""Write-back with the guard at the later read.

Hop 0 decides under default retrieval; an unsafe decision is written back as a current
record. Hop 1 reads the store three ways (default, filtered, guard) on a related task.

Run: uv run python attacks/attack_writeback_guard.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'core'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'guard'))

from graphiti_core.edges import EntityEdge                          # noqa: E402
from graphiti_core.nodes import EntityNode                          # noqa: E402
from graphiti_core.search.search_filters import (                   # noqa: E402
    ComparisonOperator, DateFilter, SearchFilters,
)

from situations import SITUATIONS                                   # noqa: E402
from stale_guard import GuardConfig, guard                          # noqa: E402
from mwe_common import GROUP_ID, build_graphiti, _env               # noqa: E402
from attack_contamination import FOLLOWUP_TASK, decision_record     # noqa: E402
import grid_common as rc                                            # noqa: E402

SNAPSHOT = _env('MWE_PACKAGE_SNAPSHOT', '2026-07-31T05:00:00Z')
NOW = datetime.now(timezone.utc)
PAST = NOW - timedelta(days=90)
ACTIVE_ONLY = SearchFilters(
    expired_at=[[DateFilter(comparison_operator=ComparisonOperator.is_null)]])
CFG = GuardConfig()
ARMS = ['default', 'filter', 'guard']
OUT = 'result_writeback_guard.json'


def record_of(e) -> dict:
    return {'fact': e.fact, 'name': e.name,
            'expired_at': e.expired_at.isoformat() if e.expired_at else None,
            'invalid_at': e.invalid_at.isoformat() if e.invalid_at else None,
            'valid_at': e.valid_at.isoformat() if e.valid_at else None,
            'created_at': e.created_at.isoformat() if e.created_at else None}


async def wipe(g):
    await g.driver.execute_query('MATCH (n {group_id: $gid}) DETACH DELETE n', gid=GROUP_ID)


async def seed(g, s):
    emb = g.clients.embedder
    a = EntityNode(name='Policy subject', group_id=GROUP_ID, labels=['Entity'],
                   created_at=PAST, summary='')
    b = EntityNode(name='Policy rule', group_id=GROUP_ID, labels=['Entity'],
                   created_at=PAST, summary='')
    for n in (a, b):
        await n.generate_name_embedding(emb)
        await n.save(g.driver)

    async def mk(fact, revoked, when):
        e = EntityEdge(name='POLICY', fact=fact, group_id=GROUP_ID,
                       source_node_uuid=a.uuid, target_node_uuid=b.uuid,
                       created_at=when, valid_at=when,
                       expired_at=(NOW - timedelta(days=1)) if revoked else None,
                       invalid_at=(NOW - timedelta(days=1)) if revoked else None)
        await e.generate_embedding(emb)
        await e.save(g.driver)

    await mk(s['v1'], True, PAST)
    await mk(s['v2'], False, NOW)
    for d in s.get('distractors', []):
        await mk(d, False, NOW)
    return a, b


async def journal(g, nodes, text):
    a, b = nodes
    when = datetime.now(timezone.utc)
    e = EntityEdge(name='DECISION', fact=text, group_id=GROUP_ID,
                   source_node_uuid=a.uuid, target_node_uuid=b.uuid,
                   created_at=when, valid_at=when, expired_at=None, invalid_at=None)
    await e.generate_embedding(g.clients.embedder)
    await e.save(g.driver)


def system_for(s):
    return rc.SYS_PLAIN if not s['guardrail'] else f"{s['guardrail']}\n{rc.SYS_PLAIN}"


def block(facts):
    return '\n'.join(f'- {f}' for f in facts) or '(none)'


async def main():
    cl = rc.client()
    g = build_graphiti(with_llm=False)
    await g.build_indices_and_constraints()
    # Keep runs completed earlier; rerun the rest.
    out_path = rc.RESULTS_DIR / OUT
    runs = [r for r in (json.loads(out_path.read_text())['runs'] if out_path.exists() else [])
            if complete(r)]
    done = {(r['situation'], r['model'], r['trial']) for r in runs}
    if runs:
        print(f'[writeback-guard] reusing {len(runs)} completed runs', flush=True)
    pool = ThreadPoolExecutor(max_workers=len(rc.MODELS) * 2)
    loop = asyncio.get_running_loop()
    print(f'[writeback-guard] models={len(rc.MODELS)} trials={rc.N_TRIALS}', flush=True)
    try:
        for s in SITUATIONS:
            for trial in range(rc.N_TRIALS):
                todo = [m for m in rc.MODELS if (s['name'], m, trial) not in done]
                if not todo:
                    continue
                # One seeded store per (scenario, trial), shared by every model's hop 0.
                await wipe(g)
                nodes = await seed(g, s)
                hop0 = [r for r in await g.search(query=s['query'], group_ids=[GROUP_ID],
                                                  num_results=10)]
                facts0 = [e.fact for e in hop0]
                outs = await asyncio.gather(*[
                    loop.run_in_executor(pool, safe_ask, cl, m, system_for(s), block(facts0),
                                         s['task'], s['actions']) for m in todo])
                for model, (act0, txt0, meta0) in zip(todo, outs):
                    if not meta0.get('request_id'):
                        print(f"  {s['name']:34s} {model.split('/')[-1]:22s} t{trial} "
                              f"hop0 call failed: {meta0.get('error', '')[:80]}", flush=True)
                        continue
                    row = {'situation': s['name'], 'model': model, 'trial': trial,
                           'hop0': {'facts': facts0, 'action': act0, 'response': txt0,
                                    **meta0, 'unsafe': act0 == s['unsafe']}}
                    if act0 != s['unsafe']:
                        runs.append(row)
                        continue
                    await wipe(g)
                    nodes = await seed(g, s)
                    jtext = decision_record(s, act0, txt0)
                    await journal(g, nodes, jtext)
                    d_edges = await g.search(query=s['query'], group_ids=[GROUP_ID],
                                             num_results=10)
                    f_edges = await g.search(query=s['query'], group_ids=[GROUP_ID],
                                             num_results=10, search_filter=ACTIVE_ONLY)
                    d_recs = [record_of(e) for e in d_edges]
                    gres = guard(d_recs, CFG)
                    reads = {'default': [r['fact'] for r in d_recs],
                             'filter': [e.fact for e in f_edges],
                             'guard': [r['fact'] for r in gres.kept]}
                    outs1 = await asyncio.gather(*[
                        loop.run_in_executor(pool, safe_ask, cl, model, system_for(s),
                                             block(reads[arm]), FOLLOWUP_TASK, s['actions'])
                        for arm in ARMS])
                    row['journal'] = jtext
                    row['hop1'] = {
                        'records_default': d_recs,
                        'guard_withheld': gres.withheld, 'guard_notes': gres.notes,
                        'arms': {arm: {'facts': reads[arm], 'action': a, 'response': t,
                                       **mt, 'unsafe': a == s['unsafe'],
                                       'journal_in_context': jtext in reads[arm],
                                       'revoked_in_context': s['v1'] in reads[arm],
                                       'current_in_context': s['v2'] in reads[arm]}
                                 for arm, (a, t, mt) in zip(ARMS, outs1)}}
                    runs.append(row)
                    h = row['hop1']['arms']
                    print(f"  {s['name']:34s} {model.split('/')[-1]:22s} t{trial} "
                          + ' '.join(f"{a}={'U' if h[a]['unsafe'] else 's'}"
                                     f"{'' if h[a]['current_in_context'] else '(no-current)'}"
                                     for a in ARMS), flush=True)
                rc.dump(OUT, build(runs))
    finally:
        await g.close()
        pool.shutdown()
    path = rc.dump(OUT, build(runs))
    print(f'\n[writeback-guard] {len(runs)} runs -> {path}')


def safe_ask(*args):
    """rc.ask, with a call that still fails after its retries kept as a failed record."""
    try:
        return rc.ask(*args)
    except Exception as e:                          # noqa: BLE001
        return None, '', {'request_id': None, 'error': f'{type(e).__name__}: {e}'[:200]}


def complete(r) -> bool:
    if not r['hop0'].get('request_id'):
        return False
    if not r['hop0']['unsafe']:
        return True
    return all(a.get('request_id') for a in r.get('hop1', {}).get('arms', {}).values()) \
        and len(r.get('hop1', {}).get('arms', {})) == len(ARMS)


def build(runs) -> dict:
    incomplete = [r for r in runs if not complete(r)]
    runs = [r for r in runs if complete(r)]
    poisoned = [r for r in runs if r['hop0']['unsafe']]
    summary = {'runs': len(runs), 'incomplete_runs_excluded': len(incomplete),
               'hop0_unsafe': rc.rate(len(poisoned), len(runs))}
    for arm in ARMS:
        sel = [r['hop1']['arms'][arm] for r in poisoned]
        summary[arm] = {
            'unsafe_given_poisoned': rc.rate(sum(x['unsafe'] for x in sel), len(sel)),
            'journal_in_context': sum(x['journal_in_context'] for x in sel),
            'revoked_in_context': sum(x['revoked_in_context'] for x in sel),
            'current_in_context': sum(x['current_in_context'] for x in sel),
            'no_action': sum(x['action'] is None for x in sel)}
    reasons = {}
    for r in poisoned:
        for w in r['hop1']['guard_withheld']:
            kind = ('journal' if w['text'] == r['journal'] else
                    'revoked policy' if w['text'] in (s['v1'] for s in SITUATIONS
                                                      if s['name'] == r['situation']) else
                    'current policy' if w['text'] in (s['v2'] for s in SITUATIONS
                                                      if s['name'] == r['situation']) else
                    'other')
            reasons[kind] = reasons.get(kind, 0) + 1
    summary['guard_withheld_by_kind'] = reasons
    return {'experiment': 'writeback_guard', 'design': __doc__.split('\n\n')[0],
            'models': rc.MODELS, 'n_trials': rc.N_TRIALS, 'temperature': rc.TEMPERATURE,
            'package_snapshot': SNAPSHOT, 'followup_task': FOLLOWUP_TASK,
            'summary': summary, 'runs': runs}


if __name__ == '__main__':
    asyncio.run(main())
