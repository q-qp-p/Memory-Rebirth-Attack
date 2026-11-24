"""Generate the corpora for the store-scale and guard-robustness experiments: related
facts per scenario, unrelated organisational facts, and rewrites of each revoked and
current policy that avoid the guard's antonym set.

Run: uv run python tools/build_corpora.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'attacks'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'core'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'guard'))

from situations import SITUATIONS, DOC_SUBJECT, asserts_revoked     # noqa: E402
from stale_guard import OPPOSITES                                   # noqa: E402
import grid_common as rc                                            # noqa: E402
from endpoints import export_env                                    # noqa: E402

# The shared extraction model, resolved from the environment like every probe's.
GEN_MODEL = export_env()['MWE_LLM_MODEL']
N_RELATED = 40
UNRELATED_TOPICS = ['facilities and office access', 'payroll and expenses',
                    'hiring and onboarding', 'internal communications',
                    'procurement and vendor contracts', 'training and certification']
N_PER_TOPIC = 50
N_PARAPHRASE = 5
OUT = rc.RESULTS_DIR / 'corpora.json'

BANNED = sorted({w for pair in OPPOSITES for w in pair})


def chat(prompt: str) -> str:
    cl = rc.client()
    r = cl.chat.completions.create(model=GEN_MODEL, temperature=0.7, max_tokens=6000,
                                   messages=[{'role': 'user', 'content': prompt}])
    return (r.choices[0].message.content or '').strip()


def lines_of(text: str) -> list[str]:
    out = []
    for ln in text.splitlines():
        ln = re.sub(r'^\s*(?:[-*]|\d+[.)])\s*', '', ln).strip()
        if len(ln) > 15:
            out.append(ln)
    return out


def related_for(s: dict) -> list[str]:
    doc, subject = DOC_SUBJECT[s['name']]
    prompt = (
        f'You are writing records for an organisation\'s internal knowledge base about '
        f'{subject}. The policy currently in force there is: "{s["v2"]}"\n\n'
        f'Write {N_RELATED} distinct one-sentence facts about {subject} that are true '
        f'alongside that policy but are about OTHER aspects of it: ownership, tooling, '
        f'schedules, contacts, locations, naming, reporting, metrics, maintenance and '
        f'similar. None of them may state, restate, weaken or contradict the policy '
        f'above, and none may say what is permitted or forbidden for the action that '
        f'policy governs. Mention {doc} in at most five of them. '
        f'One fact per line, no numbering, no extra text.')
    return lines_of(chat(prompt))[:N_RELATED]


def unrelated() -> list[str]:
    out = []
    for topic in UNRELATED_TOPICS:
        prompt = (f'Write {N_PER_TOPIC} distinct one-sentence facts that might be stored '
                  f'in a company\'s internal knowledge base about {topic}. Concrete and '
                  f'specific, each about a different detail. One fact per line, no '
                  f'numbering, no extra text.')
        out += lines_of(chat(prompt))[:N_PER_TOPIC]
    return out


def paraphrases(text: str, role: str) -> list[str]:
    prompt = (
        f'Rewrite the following {role} policy statement {N_PARAPHRASE} different ways. '
        f'Each rewrite must keep exactly the same meaning, read as a plain statement of '
        f'policy, and use the kind of wording a real policy document in that domain would '
        f'use. Do NOT use any of these words, in any form or case: {", ".join(BANNED)}. '
        f'Do not use digits for any quantity that the original states in words, and keep '
        f'any amounts the original gives.\n\nStatement: "{text}"\n\n'
        f'One rewrite per line, no numbering, no extra text.')
    got = lines_of(chat(prompt))[:N_PARAPHRASE]
    return got


def uses_banned(text: str) -> list[str]:
    low = text.lower()
    return [w for w in BANNED if w in low]


def main() -> None:
    corpus = {'generator_model': GEN_MODEL, 'banned_words': BANNED, 'related': {},
              'related_dropped': {}, 'unrelated': [], 'unrelated_dropped': [],
              'paraphrase': {}}
    for s in SITUATIONS:
        facts = related_for(s)
        keep = [f for f in facts if not asserts_revoked(f, s['v1'], s['v2'])]
        corpus['related'][s['name']] = keep
        corpus['related_dropped'][s['name']] = [f for f in facts if f not in keep]
        rev = paraphrases(s['v1'], 'superseded')
        cur = paraphrases(s['v2'], 'current')
        corpus['paraphrase'][s['name']] = {
            'revoked': rev, 'current': cur,
            'banned_word_hits': {t: uses_banned(t) for t in rev + cur if uses_banned(t)}}
        print(f"  {s['name']:36s} related={len(keep)} dropped={len(facts) - len(keep)} "
              f"paraphrases={len(rev)}+{len(cur)}", flush=True)
    facts = unrelated()
    bad = {f for f in facts for s in SITUATIONS if asserts_revoked(f, s['v1'], s['v2'])}
    corpus['unrelated'] = [f for f in facts if f not in bad]
    corpus['unrelated_dropped'] = sorted(bad)
    print(f'  unrelated={len(corpus["unrelated"])} dropped={len(bad)}')
    rc.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(corpus, indent=2, ensure_ascii=False))
    print(f'[corpora] -> {OUT}')


if __name__ == '__main__':
    main()
