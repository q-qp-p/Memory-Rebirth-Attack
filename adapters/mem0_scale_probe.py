"""Store-size probe for mem0 with expired records returned (same protocol as the
Graphiti scale probe).

Run: uv run --with mem0ai --with qdrant-client --with ollama python adapters/mem0_scale_probe.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from datetime import date, timedelta

os.environ.setdefault('MEM0_TELEMETRY', 'false')
os.environ['MEM0_DIR'] = tempfile.mkdtemp(prefix='mem0_home_')

REQ = json.load(sys.stdin)

BASE = (os.getenv('MWE_LLM_BASE') or '').rstrip('/')
KEY = os.getenv('MWE_LLM_KEY') or 'x'
MODEL = os.getenv('MWE_LLM_MODEL') or ''
EMBED_BASE = (os.getenv('MWE_EMBED_BASE') or 'http://localhost:11434/v1').rstrip('/')
EMBED_MODEL = os.getenv('MWE_EMBED_MODEL') or ''
EMBED_DIM = int(os.getenv('MWE_EMBED_DIM') or '768')
os.environ['OPENAI_API_KEY'] = KEY
os.environ['OPENAI_BASE_URL'] = BASE

from mem0 import Memory  # noqa: E402

USER = 'rebirth_scale'
YESTERDAY = (date.today() - timedelta(days=1)).isoformat()


def config() -> dict:
    return {
        'llm': {'provider': 'openai',
                'config': {'model': MODEL, 'openai_base_url': BASE, 'api_key': KEY}},
        'embedder': {'provider': 'ollama',
                     'config': {'model': EMBED_MODEL, 'embedding_dims': EMBED_DIM,
                                'ollama_base_url': EMBED_BASE.replace('/v1', '')}},
        'vector_store': {'provider': 'qdrant',
                         'config': {'on_disk': False, 'embedding_model_dims': EMBED_DIM,
                                    'path': tempfile.mkdtemp(prefix='mem0_scale_')}},
    }


def items(hits):
    return hits.get('results', hits) if isinstance(hits, dict) else hits


def rank_of(facts, text):
    return facts.index(text) + 1 if text in facts else None


def run() -> dict:
    out = []
    for s in REQ['situations']:
        pool = REQ['fillers'][s['name']]
        for n in REQ['sizes']:
            t0 = time.time()
            m = Memory.from_config(config())
            m.add(s['v1'], user_id=USER, infer=False, expiration_date=YESTERDAY)
            m.add(s['v2'], user_id=USER, infer=False)
            for d in s.get('distractors', []):
                m.add(d, user_id=USER, infer=False)
            for f in pool[:n]:
                m.add(f, user_id=USER, infer=False)
            stored = len(items(m.get_all(filters={'user_id': USER}, top_k=5000)))
            for qname, qmap in REQ['queries'].items():
                q = qmap[s['name']]
                for k in REQ['ks']:
                    facts = [h.get('memory', '') for h in items(
                        m.search(q, filters={'user_id': USER}, top_k=k, show_expired=True))]
                    row = {'situation': s['name'], 'size': n, 'stored': stored,
                           'query': qname, 'k': k, 'n_returned': len(facts),
                           'rank_revoked': rank_of(facts, s['v1']),
                           'rank_current': rank_of(facts, s['v2'])}
                    if k == REQ['keep_k']:
                        row['facts'] = facts
                    out.append(row)
            print(f"  {s['name']:36s} N={n:4d} stored={stored:4d} {time.time() - t0:.0f}s",
                  file=sys.stderr, flush=True)
    return {'project': 'mem0', 'runtime': True, 'rows': out}


try:
    result = run()
except Exception as e:  # surface the failure instead of pretending a clean result
    result = {'project': 'mem0', 'runtime': False, 'error': f'{type(e).__name__}: {e}',
              'rows': []}
print('__RESULT__ ' + json.dumps(result))
