"""
Mechanical multi-hop training questions from allowed datasets (no competition Qs).

Maeda / Hoshina style:
- Link two allowed QA items with a fixed Japanese template (rule-based, not human-edited).
- Keep the *second* item's answers as gold (final-hop answer).
- Optionally emit paraphrase variants with fixed rewrite templates (no extra LLM required).

All processing is mechanical → Colab-allowed.
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence

from proxy_eval import ProxyExample, load_jemhopqa, load_jsquad, load_niilc


# Fixed bridge templates (short-answer / always-answer friendly; not comparison/YN specialized)
_BRIDGE_TMPLS = [
    "{q1}また、続けて次にも答えてください。{q2}",
    "{q1}そのうえで、次の問いにも答えてください。{q2}",
    "次の二つの問いに順に答え、最後の問いの答えだけを答えてください。第一問:{q1} 第二問:{q2}",
]

# Fixed paraphrase wrappers for the bridged question (mechanical wording diversity)
_PARAPHRASE_WRAP = [
    "{q}",
    "資料に基づき、次に答えてください。{q}",
    "以下の質問の最終的な答えを短く答えてください。{q}",
]


def _bridge(q1: str, q2: str, rng: random.Random) -> str:
    return rng.choice(_BRIDGE_TMPLS).format(q1=q1.strip(), q2=q2.strip())


def _paraphrase(q: str, rng: random.Random) -> str:
    return rng.choice(_PARAPHRASE_WRAP).format(q=q.strip())


def load_synth_twohop(
    *,
    max_pairs: int = 800,
    seed: int = 42,
    include_jsquad: bool = False,
    include_niilc: bool = True,
    paraphrase_extra: int = 1,
) -> List[ProxyExample]:
    """
    Build synthetic two-hop questions by pairing allowed-dataset items.
    Gold = second question's answers (final hop).
    """
    rng = random.Random(seed)
    pool: List[ProxyExample] = list(load_jemhopqa("train"))
    if include_niilc:
        pool.extend(load_niilc("all"))
    if include_jsquad:
        pool.extend(load_jsquad("train", max_raw=3000))

    rng.shuffle(pool)
    # Prefer pairing distinct sources when possible
    examples: List[ProxyExample] = []
    i = 0
    while i + 1 < len(pool) and len(examples) < max_pairs:
        a, b = pool[i], pool[i + 1]
        i += 2
        if not a.question or not b.question or not b.answers:
            continue
        bridged = _bridge(a.question, b.question, rng)
        examples.append(
            ProxyExample(
                q_id=f"synth2hop_{len(examples)}",
                question=bridged,
                answers=list(b.answers),
                source="SynthTwoHop",
                meta={"q1_id": a.q_id, "q2_id": b.q_id, "kind": "bridge"},
            )
        )
        for p in range(int(paraphrase_extra)):
            if len(examples) >= max_pairs:
                break
            examples.append(
                ProxyExample(
                    q_id=f"synth2hop_{len(examples)}",
                    question=_paraphrase(bridged, rng),
                    answers=list(b.answers),
                    source="SynthTwoHop",
                    meta={
                        "q1_id": a.q_id,
                        "q2_id": b.q_id,
                        "kind": "paraphrase",
                        "p": p,
                    },
                )
            )
    print(f"[synth_twohop] pairs/examples={len(examples)} (max_pairs={max_pairs})")
    return examples
