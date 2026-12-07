import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from loopres.model import LoopResConfig, LoopResForCausalLM, LoopResLlamaConfig, LoopResLlamaForCausalLM

# Each family's base config, base model, LoopRes config and LoopRes model.
CLASSES = {
    "qwen3": (Qwen3Config, Qwen3ForCausalLM, LoopResConfig, LoopResForCausalLM),
    "llama": (LlamaConfig, LlamaForCausalLM, LoopResLlamaConfig, LoopResLlamaForCausalLM),
}


def tiny_config(attn_implementation: str = "eager", layers: int = 2, family: str = "qwen3", **loop):
    """A small configuration of `family` with tied embeddings; `loop` keys make it the family's LoopRes config."""
    base, _, looped, _ = CLASSES[family]
    cls = looped if loop else base
    # Only Qwen3 has a sliding window to switch off.
    extra = {"sliding_window": None} if family == "qwen3" else {}
    return cls(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
        attn_implementation=attn_implementation,
        **extra,
        **loop,
    )


def tiny_lm(attn_implementation: str = "eager", seed: int = 0, layers: int = 2, family: str = "qwen3"):
    """A small random base model of `family`, in float32."""
    torch.manual_seed(seed)
    return CLASSES[family][1](tiny_config(attn_implementation, layers, family)).eval()


def tiny_loopres(attn_implementation: str = "eager", seed: int = 0, layers: int = 6, family: str = "qwen3", **loop):
    """A small random LoopRes model of `family`, in float32: three steps over core layers 1-5 in two blocks unless
    `loop` says otherwise."""
    loop = {"steps": 3, "loop_layers": [1, 5], "attn_res_blocks": 2, "previous_step": 1} | loop
    torch.manual_seed(seed)
    return CLASSES[family][3](tiny_config(attn_implementation, layers, family, **loop)).eval()
