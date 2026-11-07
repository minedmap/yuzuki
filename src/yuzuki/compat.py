"""transformers 5.x 호환 패치.

Kanana 1.5 2.1B: hidden 1792 / heads 24 (head_dim=128 명시) → LlamaConfig.validate_architecture가
hidden%heads 검사로 거부. head_dim이 명시된 경우는 정상 구조이므로 검사를 head_dim 기준으로 완화.
"""
from __future__ import annotations


def patch_llama_config() -> None:
    from transformers.models.llama import configuration_llama as m

    def validate_architecture(self):
        hd = getattr(self, "head_dim", None)
        if not hd and self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size not divisible by num_attention_heads and no head_dim")

    m.LlamaConfig.validate_architecture = validate_architecture
    vs = getattr(m.LlamaConfig, "__class_validators__", None)
    if isinstance(vs, list):
        m.LlamaConfig.__class_validators__ = [
            validate_architecture if getattr(v, "__name__", "") == "validate_architecture" else v
            for v in vs]


patch_llama_config()
