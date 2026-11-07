"""SFT 학습 (Stage 0 / Stage 1). HF Trainer + template.py 마스킹.

T4(Turing): bf16·flash-attn 불가 → fp16 AMP(fp32 master) + sdpa.
packing 대신 group_by_length(동적 패딩): varlen attention 분리 packing은 flash-attn 필요.
실행: torchrun --nproc_per_node 2 -m yuzuki.train.sft --config configs/stage0_sft.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import Dataset

from .. import compat  # noqa: F401  (Kanana LlamaConfig 검증 패치)
from ..template import GENERIC_SYSTEM, CORE_SYSTEM, SFTCollator, set_format, tokenize_with_labels
from ..tokenizer_setup import setup_model, setup_tokenizer

SYSTEMS = {"generic": GENERIC_SYSTEM, "core": CORE_SYSTEM}


class JsonlSFT(Dataset):
    def __init__(self, tok, sources: list[dict], max_len: int, seed: int, split: str):
        rnd = random.Random(seed)
        rows = []
        for s in sources:
            path = s[split] if split in s else None
            if not path or not Path(path).exists():
                continue
            with open(path) as f:
                data = [json.loads(l) for l in f]
            if "max_samples" in s and split == "train":
                rnd.shuffle(data)
                data = data[: s["max_samples"]]
            if "val_max" in s and split == "val":
                rnd.shuffle(data)
                data = data[: s["val_max"]]
            sys_text = SYSTEMS[s.get("system", "core")]
            for r in data:
                rows.append((r["messages"], SYSTEMS.get(r.get("system"), sys_text)))
        rnd.shuffle(rows)
        self.items, skipped = [], 0
        for msgs, sys_text in rows:
            f = tokenize_with_labels(tok, msgs, max_len=max_len, system=sys_text)
            if all(l == -100 for l in f["labels"]):
                skipped += 1
                continue
            self.items.append(f)
        print(f"[data] {split}: {len(self.items)} samples (skipped {skipped} no-label)", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[], help="key=value (yaml 값)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for kv in a.override:
        k, v = kv.split("=", 1)
        cfg[k] = yaml.safe_load(v)

    rank = int(os.environ.get("RANK", 0))
    ts = os.environ.get("RUN_TS") or time.strftime("%Y%m%d-%H%M%S")
    out = Path(cfg.get("runs_dir", "runs")) / cfg["stage"] / ts
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(a.config, out / "config.yaml")
        (out / "config_resolved.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1))

    init = cfg["init"]
    set_format(cfg.get("chat_format", "chatml"))
    is_base = init == "Qwen/Qwen3-0.6B-Base"
    tok = setup_tokenizer() if is_base else AutoTokenizer.from_pretrained(init)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32,
                                                 attn_implementation="sdpa")
    if is_base:
        setup_model(model, tok)

    if cfg.get("lora"):
        from peft import LoraConfig, get_peft_model
        lc = cfg["lora"]
        model = get_peft_model(model, LoraConfig(
            r=lc["r"], lora_alpha=lc.get("alpha", 2 * lc["r"]), lora_dropout=lc.get("dropout", 0.05),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM"))
        if cfg.get("gradient_checkpointing", True):
            model.enable_input_require_grads()
        model.print_trainable_parameters()

    train = JsonlSFT(tok, cfg["data"], cfg["max_len"], cfg.get("seed", 42), "train")
    val = JsonlSFT(tok, cfg["data"], cfg["max_len"], cfg.get("seed", 42), "val")

    world = int(os.environ.get("WORLD_SIZE", 1))
    eff_bs = cfg["per_device_bs"] * cfg["grad_accum"] * world
    steps_per_epoch = math.ceil(len(train) / eff_bs)
    save_steps = max(1, int(steps_per_epoch * cfg.get("save_every_epoch", 0.5)))

    args = TrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=cfg["per_device_bs"],
        per_device_eval_batch_size=cfg["per_device_bs"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=float(cfg["lr"]),
        lr_scheduler_type="cosine",
        warmup_steps=float(cfg.get("warmup_ratio", 0.03)),
        num_train_epochs=cfg["epochs"],
        max_steps=cfg.get("max_steps", -1),
        weight_decay=cfg.get("weight_decay", 0.0),
        fp16=cfg.get("fp16", True),
        bf16=cfg.get("bf16", False),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        train_sampling_strategy="group_by_length",
        logging_steps=cfg.get("logging_steps", 20),
        eval_strategy="steps",
        eval_steps=save_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=cfg.get("save_total_limit", 6),
        report_to=[],
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False,
        seed=cfg.get("seed", 42),
        optim=cfg.get("optim", "adamw_torch"),
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=SFTCollator(tok.pad_token_id))
    trainer.train(resume_from_checkpoint=cfg.get("resume"))
    if rank == 0:
        final = out / "final"
        trainer.save_model(str(final))
        tok.save_pretrained(str(final))
        (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
        print(f"[done] saved {final}", flush=True)


if __name__ == "__main__":
    main()
