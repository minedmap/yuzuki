"""CPU 스모크: Kanana config로 1-layer 랜덤 모델 만들어 sft.py LoRA 경로 2 step 실행."""
import os
import sys

import yuzuki.compat  # noqa: F401
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

D = os.path.join(os.environ.get("TMPDIR", "/tmp"), "kanana_tiny")
cfg = AutoConfig.from_pretrained("kakaocorp/kanana-1.5-2.1b-instruct-2505")
cfg.num_hidden_layers = 1
m = AutoModelForCausalLM.from_config(cfg)
m.save_pretrained(D)
AutoTokenizer.from_pretrained("kakaocorp/kanana-1.5-2.1b-instruct-2505").save_pretrained(D)
print("saved", D)
sys.exit(0)
