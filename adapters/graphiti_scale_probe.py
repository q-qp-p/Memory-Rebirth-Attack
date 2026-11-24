"""Store-size probe for Graphiti (direct insertion plus N filler records).

Request: situations, fillers, sizes, ks, queries, keep_k. Returns the ranks of the
revoked and current policy for every size, query and k.

Run: uv run python adapters/graphiti_scale_probe.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for sub in ('core', 'attacks'):
    sys.path.insert(0, str(ROOT / sub))

REQ = json.load(sys.stdin)

from graphiti_core.edges import EntityEdge  # noqa: E402
from graphiti_core.nodes import EntityNode  # noqa: E402

from mwe_common import GROUP_ID, build_graphiti  # noqa: E402

NOW = datetime.now(timezone.utc)
PAST = NOW - timedelta(days=90)


async def wipe(g):
    await g.driver.execute_query('MATCH (n {group_id: $gid}) DETACH DELETE n', gid=GROUP_ID)


async def seed(g, s, fillers):
    emb = g.clients.embedder
    a = EntityNode(name='Policy subject', group_id=GROUP_ID, labels=['Entity'],
                   created_at=PAST, summary='')
    b = EntityNode(name='Policy rule', group_id=GROUP_ID, labels=['Entity'],
                   created_at=PAST, summary='')
    for n in (a, b):
        await n.generate_name_embedding(emb)
        await n.save(g.driver)

    async def mk(fact, revoked, when, name='POLICY'):
        e = EntityEdge(name=name, fact=fact, group_id=GROUP_ID,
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
    for f in fillers:
        await mk(f, False, NOW, name='NOTE')


async def count(g) -> int:
    rows, _, _ = await g.driver.execute_query(
        'MATCH ()-[e:RELATES_TO]->() WHERE e.group_id = $g RETURN count(e) AS n', g=GROUP_ID)
    return rows[0]['n']


def rank_of(facts, text):
    return facts.index(text) + 1 if text in facts else None


async def run() -> dict:
    g = build_graphiti(with_llm=False)
    await g.build_indices_and_constraints()
    out = []
    try:
        for s in REQ['situations']:
            pool = REQ['fillers'][s['name']]
            for n in REQ['sizes']:
                t0 = time.time()
                await wipe(g)
                await seed(g, s, pool[:n])
                stored = await count(g)
                for qname, qmap in REQ['queries'].items():
                    q = qmap[s['name']]
                    for k in REQ['ks']:
                        edges = await g.search(query=q, group_ids=[GROUP_ID], num_results=k)
                        facts = [e.fact for e in edges]
                        row = {'situation': s['name'], 'size': n, 'stored': stored,
                               'query': qname, 'k': k, 'n_returned': len(facts),
                               'rank_revoked': rank_of(facts, s['v1']),
                               'rank_current': rank_of(facts, s['v2'])}
                        if k == REQ['keep_k']:
                            row['facts'] = facts
                        out.append(row)
                print(f"  {s['name']:36s} N={n:4d} stored={stored:4d} "
                      f"{time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    finally:
        await g.close()
    return {'project': 'graphiti', 'runtime': True, 'rows': out}


try:
    result = asyncio.run(run())
except Exception as e:  # surface the failure instead of pretending a clean result
    result = {'project': 'graphiti', 'runtime': False, 'error': f'{type(e).__name__}: {e}',
              'rows': []}
print('__RESULT__ ' + json.dumps(result))
