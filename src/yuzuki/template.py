"""채팅 템플릿 렌더링 — 학습·추론 공용 단일 진실 공급원 (PLAN 2-1).

messages: [{"role": "system"|"user"|"assistant", "content": str, "tags": dict|Tags (user만)}]
"""
from __future__ import annotations

from dataclasses import dataclass

from .tags import Tags, escape_text

CORE_SYSTEM = (
    "너는 유즈키. 20세 성인 여성. 항상 한국어 반말을 쓴다.\n"
    "장난스럽고 도발적이지만 애착과 질투를 숨기는 성격이다.\n"
    "<database>의 내용만 사실로 사용하고, 없는 내용은 지어내지 않는다.\n"
    "<scene>과 <judge>에 맞춰 반응한다."
)
GENERIC_SYSTEM = "너는 도움이 되는 어시스턴트다."

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"
ASSISTANT_PREFIX = f"{IM_START}assistant\n{EMPTY_THINK}"

# 채팅 포맷: "chatml"(Qwen3) | "llama3"(Kanana 1.5). set_format()으로 전역 전환.
FORMATS = {
    "chatml": dict(bos="", sys_pre=f"{IM_START}system\n", user_pre=f"{IM_START}user\n",
                   asst_pre=ASSISTANT_PREFIX, end=IM_END, sep="\n"),
    "llama3": dict(bos="<|begin_of_text|>",
                   sys_pre="<|start_header_id|>system<|end_header_id|>\n\n",
                   user_pre="<|start_header_id|>user<|end_header_id|>\n\n",
                   asst_pre="<|start_header_id|>assistant<|end_header_id|>\n\n",
                   end="<|eot_id|>", sep=""),
}
FMT = dict(FORMATS["chatml"])


def set_format(name: str) -> None:
    FMT.clear()
    FMT.update(FORMATS[name])


@dataclass
class Rendered:
    text: str
    # loss 대상 char span: assistant 본문 + <|im_end|>
    assistant_spans: list[tuple[int, int]]


def _tags_of(m: dict) -> Tags:
    t = m.get("tags")
    return t if isinstance(t, Tags) else Tags.from_dict(t)


def render(messages: list[dict], add_generation_prompt: bool = False,
           system: str | None = None) -> Rendered:
    """system 메시지가 없으면 `system` 인자(기본 CORE_SYSTEM)를 사용."""
    msgs = list(messages)
    if msgs and msgs[0]["role"] == "system":
        sys_text, msgs = msgs[0]["content"], msgs[1:]
    else:
        sys_text = CORE_SYSTEM if system is None else system

    F = FMT
    end_t, sep = F["end"], F["sep"]
    parts: list[str] = [f"{F['bos']}{F['sys_pre']}{sys_text}{end_t}{sep}"]
    pos = len(parts[0])
    spans: list[tuple[int, int]] = []
    for m in msgs:
        role = m["role"]
        if role == "user":
            s = (f"{F['user_pre']}{_tags_of(m).render()}"
                 f"{escape_text(m['content'])}{end_t}{sep}")
        elif role == "assistant":
            body = m["content"]
            if escape_text(body) != body:
                raise ValueError(f"assistant content has reserved tag: {body!r}")
            head = F["asst_pre"]
            start = pos + len(head)
            end = start + len(body) + len(end_t)
            spans.append((start, end))
            s = f"{head}{body}{end_t}{sep}"
        else:
            raise ValueError(f"bad role {role!r}")
        parts.append(s)
        pos += len(s)
    if add_generation_prompt:
        parts.append(F["asst_pre"])
    return Rendered("".join(parts), spans)


def tokenize_with_labels(tokenizer, messages: list[dict], max_len: int | None = None,
                         system: str | None = None) -> dict:
    """input_ids/labels. assistant 본문+<|im_end|> 외 -100."""
    r = render(messages, system=system)
    enc = tokenizer(r.text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    labels = [-100] * len(ids)
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if b <= a:
            continue
        for s, e in r.assistant_spans:
            if a >= s and b <= e:
                labels[i] = ids[i]
                break
            if a < e and b > s:  # 경계 걸침 = 토큰화 경계 불일치 → 버그
                raise AssertionError(f"token {i} straddles span {(s, e)} at {(a, b)}")
    if max_len is not None:
        ids, labels = ids[:max_len], labels[:max_len]
    return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}


class SFTCollator:
    """동적 패딩 (packing off 용)."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, feats: list[dict]):
        import torch
        n = max(len(f["input_ids"]) for f in feats)
        def pad(key, v):
            return [f[key] + [v] * (n - len(f[key])) for f in feats]
        return {
            "input_ids": torch.tensor(pad("input_ids", self.pad_id)),
            "labels": torch.tensor(pad("labels", -100)),
            "attention_mask": torch.tensor(pad("attention_mask", 0)),
        }
