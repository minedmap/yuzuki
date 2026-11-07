"""convert_lora_to_gguf.py 래퍼 (Kanana LlamaConfig 검증 패치 적용)."""
import runpy
import sys

import yuzuki.compat  # noqa: F401

sys.path.insert(0, "/home/ubuntu/llama.cpp")
sys.argv = ["convert_lora_to_gguf.py"] + sys.argv[1:]
runpy.run_path("/home/ubuntu/llama.cpp/convert_lora_to_gguf.py", run_name="__main__")
