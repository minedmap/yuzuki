"""special token 등록 + embedding 처리 (PLAN 2-4).

Qwen3-0.6B-Base: len(tokenizer)=151669, embedding rows=151936(패딩), tied.
새 토큰 6개 id(151669~151674)는 기존 embedding 행 안에 들어가므로 resize 불필요.
resize_token_embeddings(len(tok)) 를 그대로 호출하면 오히려 행이 줄어든다 → 금지.
"""
from __future__ import annotations

import argparse

from .tags import SPECIAL_TAG_TOKENS

BASE_MODEL = "Qwen/Qwen3-0.6B-Base"
EXISTING = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")


def setup_tokenizer(name: str = BASE_MODEL):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    for t in EXISTING:
        ids = tok.encode(t, add_special_tokens=False)
        assert len(ids) == 1, (t, ids)
    tok.add_special_tokens({"additional_special_tokens": list(SPECIAL_TAG_TOKENS)},
                           replace_extra_special_tokens=False)
    for t in SPECIAL_TAG_TOKENS + EXISTING:
        ids = tok.encode(t, add_special_tokens=False)
        assert len(ids) == 1, (t, ids)
    tok.pad_token = "<|endoftext|>"
    return tok


def setup_model(model, tok):
    """새 토큰 행을 기존(원 vocab) embedding 평균으로 초기화. tied면 lm_head 자동 일치."""
    import torch
    emb = model.get_input_embeddings()
    n_rows = emb.weight.shape[0]
    if len(tok) > n_rows:
        model.resize_token_embeddings(len(tok), pad_to_multiple_of=64)
        emb = model.get_input_embeddings()
    new_ids = tok.convert_tokens_to_ids(list(SPECIAL_TAG_TOKENS))
    old_n = min(new_ids)
    with torch.no_grad():
        mean = emb.weight[:old_n].float().mean(0).to(emb.weight.dtype)
        for i in new_ids:
            emb.weight[i] = mean
        tied = model.config.tie_word_embeddings
        head = model.get_output_embeddings()
        if head is not None and not tied:
            hmean = head.weight[:old_n].float().mean(0).to(head.weight.dtype)
            for i in new_ids:
                head.weight[i] = hmean
        if tied and head is not None:
            assert head.weight.data_ptr() == emb.weight.data_ptr(), "tie broken"
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/tokenizer")
    a = ap.parse_args()
    tok = setup_tokenizer()
    tok.save_pretrained(a.out)
    print({t: tok.convert_tokens_to_ids(t) for t in SPECIAL_TAG_TOKENS}, len(tok))


if __name__ == "__main__":
    main()
