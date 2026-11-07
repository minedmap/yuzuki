#!/bin/bash
# Kanana v3: watch → 에폭 어댑터 다운 → LoRA merge(bf16, CPU) → GGUF Q4_0. 웹 교체는 수동(샘플 검증 후).
set -euo pipefail
SLUG=yuzuki-stage1-kanana-v3; KG=~/kaggle-mcp/.venv/bin/kaggle
cd ~/yuzuki
bash kaggle/watch.sh "$SLUG" 300
OUT=runs/kaggle/$SLUG
$KG kernels output minedmap/$SLUG -p "$OUT" --file-pattern 'checkpoint-[0-9]+/(adapter_|tokenizer|chat_template).*' >> "$OUT/status.log" 2>&1 || true
FINAL=$(find "$OUT" -type d -name final | head -1)
[[ -f "$FINAL/adapter_model.safetensors" ]] || { echo "NO_ADAPTER" >> "$OUT/status.log"; exit 1; }
MERGED=$OUT/merged
.venv/bin/python - "$FINAL" "$MERGED" <<'PY'
import sys, torch
from yuzuki import compat  # noqa: Kanana head_dim 검증 패치
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
ad, out = sys.argv[1], sys.argv[2]
base = AutoModelForCausalLM.from_pretrained("kakaocorp/kanana-1.5-2.1b-instruct-2505", dtype=torch.bfloat16)
m = PeftModel.from_pretrained(base, ad).merge_and_unload()
m.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(ad).save_pretrained(out)
print("merged", out)
PY
F16=$OUT/merged-f16.gguf; Q=~/models/yuzuki-kanana-v3-merged-Q4_0.gguf
PYTHONPATH=src .venv/bin/python ~/llama.cpp/convert_hf_to_gguf.py "$MERGED" --outtype f16 --outfile "$F16"
~/llama.cpp/build/bin/llama-quantize "$F16" "$Q" Q4_0
rm -f "$F16"; rm -rf "$MERGED"
ls -la "$Q" >> "$OUT/status.log"
echo "$(date +%H:%M) MERGED_GGUF_OK" >> "$OUT/status.log"
