import pytest

from yuzuki.template import tokenize_with_labels
from yuzuki.tokenizer_setup import setup_tokenizer, setup_model
from test_template import MSGS, TAGS


@pytest.fixture(scope='module')
def tok():
    return setup_tokenizer()


def test_mask(tok):
    msgs = MSGS + [{"role": "user", "content": "비밀", "tags": TAGS},
                   {"role": "assistant", "content": "……뭐야, 말해봐ㅋㅋ"}]
    f = tokenize_with_labels(tok, msgs)
    kept = [i for i, l in zip(f["input_ids"], f["labels"]) if l != -100]
    # 연속 구간별 디코드
    segs, cur = [], []
    for i, l in zip(f["input_ids"], f["labels"]):
        if l != -100:
            cur.append(i)
        elif cur:
            segs.append(tok.decode(cur)); cur = []
    if cur:
        segs.append(tok.decode(cur))
    assert segs == ["늦었네. 어디 갔다 왔어?<|im_end|>", "……뭐야, 말해봐ㅋㅋ<|im_end|>"]
    assert tok.convert_tokens_to_ids("<think>") not in kept


def test_embedding_init(tok):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.bfloat16)
    n = m.get_input_embeddings().weight.shape[0]
    setup_model(m, tok)
    w = m.get_input_embeddings().weight
    assert w.shape[0] == n == 151936
    assert torch.equal(w[151669], w[151674])
    assert m.get_output_embeddings().weight.data_ptr() == w.data_ptr()
