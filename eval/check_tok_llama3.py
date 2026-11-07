"""Kanana(llama3 포맷) 토큰화/마스킹 검증."""
import json
import random
import sys

import yuzuki.compat  # noqa: F401
from transformers import AutoTokenizer

from yuzuki.template import CORE_SYSTEM, GENERIC_SYSTEM, set_format, tokenize_with_labels

set_format("llama3")
tok = AutoTokenizer.from_pretrained("kakaocorp/kanana-1.5-2.1b-instruct-2505")
print(tok.pad_token, tok.pad_token_id, tok.eos_token)
rows = [json.loads(l) for l in open("data/processed/persona_v2/train.jsonl")]
L, bad = [], 0
for r in rows:
    try:
        L.append(len(tokenize_with_labels(tok, r["messages"], system=CORE_SYSTEM)["input_ids"]))
    except AssertionError:
        bad += 1
print("persona n", len(L), "bad", bad, "avg", sum(L) / len(L), "max", max(L), "total", sum(L))
s = [json.loads(l) for l in open("data/processed/stage0/train.jsonl")]
random.seed(1)
s = random.sample(s, 2000)
bad = 0
for r in s:
    try:
        tokenize_with_labels(tok, r["messages"], max_len=2048, system=GENERIC_SYSTEM)
    except Exception:
        bad += 1
print("stage0 bad", bad)
f = tokenize_with_labels(tok, rows[0]["messages"], system=CORE_SYSTEM)
print(repr(tok.decode(f["input_ids"])[:700]))
print("LABELED:", repr(tok.decode([i for i, l in zip(f["input_ids"], f["labels"]) if l != -100])[:300]))
sys.exit(0)
