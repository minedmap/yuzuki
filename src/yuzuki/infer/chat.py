"""로컬 CLI: 외부 DB/scene/judge 주입 흉내 + <rebirth> (PLAN Phase 7).

python -m yuzuki.infer.chat --model runs/stage1/.../final --facts data/raw/facts.json \
    --memory sessions/memory.json --scene "mood=기본 intensity=0 stage=처음" --judge "mode=일상 length=short"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..tags import Judge, Scene
from .session import Session

MAX_NEW = {"short": 64, "medium": 160, "long": 400}


def load_lines(p: str | None, key: str = "text") -> list[str]:
    if not p or not Path(p).exists():
        return []
    data = json.loads(Path(p).read_text())
    return [d[key] if isinstance(d, dict) else str(d) for d in data]


class Generator:
    def __init__(self, model_dir: str, dtype: str = "auto", int8: bool = False,
                 temperature=0.8, top_p=0.9, repetition_penalty=1.08):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        kw = {}
        if int8:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dt = {"auto": torch.float16 if dev == "cuda" else torch.float32,
              "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dt, **kw).to(dev).eval()
        self.dev = dev
        self.gen_kw = dict(do_sample=True, temperature=temperature, top_p=top_p,
                           repetition_penalty=repetition_penalty)
        self.im_end = [self.tok.convert_tokens_to_ids(x) for x in ("<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>", "<|im_start|>")]
        self.length = "short"

    def __call__(self, prompt: str) -> str:
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.dev)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=MAX_NEW[self.length],
                                      eos_token_id=self.im_end, pad_token_id=self.tok.pad_token_id,
                                      **self.gen_kw)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--facts", default="data/raw/facts.json")
    ap.add_argument("--memory", default="sessions/memory.json")
    ap.add_argument("--session-dir", default="sessions")
    ap.add_argument("--scene", default="mood=기본 intensity=0 stage=처음")
    ap.add_argument("--judge", default="mode=일상 length=short")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--int8", action="store_true")
    a = ap.parse_args()
    g = Generator(a.model, a.dtype, a.int8)
    s = Session(Path(a.session_dir), facts=load_lines(a.facts), memory=load_lines(a.memory))
    s.scene, s.judge = Scene.parse(a.scene), Judge.parse(a.judge)
    print("명령: /scene k=v..., /judge k=v..., /mem 텍스트, <rebirth>, /quit")
    while True:
        try:
            u = input("나> ")
        except EOFError:
            break
        if u.strip() == "/quit":
            break
        if u.startswith("/scene "):
            s.scene = Scene.parse(u[7:]); continue
        if u.startswith("/judge "):
            s.judge = Judge.parse(u[7:]); continue
        if u.startswith("/mem "):
            s.memory.append(u[5:].strip()); continue
        g.length = s.judge.length
        mode, reply = s.handle(u, g)
        if mode == "rebirth":
            print("[세션 초기화됨]")
        print(f"유즈키> {reply}")
    Path(a.memory).parent.mkdir(parents=True, exist_ok=True)
    Path(a.memory).write_text(json.dumps(s.memory, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
