"""Small synthetic checkpoint, generated only in the test artifact directory."""

import json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file


def make_checkpoint(directory):
    p = Path(directory)
    c = dict(model_type="iquest_q1", hidden_size=8, head_dim=4, rotary_dim=2,
             num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
             num_experts=4, num_experts_per_tok=2, intermediate_size=8,
             dense_intermediate_size=16, vocab_size=16, max_position_embeddings=32,
             mlp_only_layers=[0], use_hybrid_layers=True, first_layers_types=["full_attention"],
             hybrid_layers_types_block=[], num_hybrid_layers_block=0, last_layers_types=["sliding_attention"],
             sliding_window=3, rope_theta=10000.0, swa_rope_theta=1000.0,
             enable_sink_attention=True, rms_norm_eps=1e-6, ffn_out_scale=0.6,
             first_layer_ffn_out_scale=0.8, first_layer_attn_out_scale=1.2)
    generator = torch.Generator().manual_seed(17)
    tensors = {}

    def add(name, shape, norm=False):
        tensors[name] = torch.ones(shape) if norm else torch.randn(shape, generator=generator) * 0.2

    add("model.embed_tokens.weight", (16, 8))
    add("model.norm.weight", (8,), True)
    add("lm_head.weight", (16, 8))
    for i in range(2):
        pre = f"model.layers.{i}."
        for norm in ("attention_norm", "attn_out_norm", "feed_forward_norm"):
            add(pre + norm + ".weight", (8,), True)
        if i == 0:
            add(pre + "ffn_out_norm.weight", (8,), True)
        for kind, width in (("q", 16), ("k", 8), ("v", 8)):
            add(pre + f"self_attn.{kind}_proj.weight", (width, 8))
        add(pre + "self_attn.o_proj.weight", (8, 16))
        for norm in ("q_norm", "k_norm"):
            add(pre + "self_attn." + norm + ".weight", (4,), True)
        add(pre + "self_attn.sink_k", (2, 4))
        if i == 0:
            add(pre + "mlp.gate_proj.weight", (16, 8))
            add(pre + "mlp.up_proj.weight", (16, 8))
            add(pre + "mlp.down_proj.weight", (8, 16))
        else:
            add(pre + "mlp.router.weight", (4, 8))
            add(pre + "mlp.experts.fc", (4, 16, 8))
            add(pre + "mlp.experts.proj", (4, 8, 8))
    (p / "config.json").write_text(json.dumps(c))
    save_file(tensors, p / "model.safetensors")
    return c


def make_draft_checkpoint(directory, config):
    """Release-layout recursive draft with deliberately different embeddings/head."""
    p = Path(directory)
    target = load_file(p / "model.safetensors")
    draft = {name.replace("model.layers.1.", "mtp.mtp_model_layer."): value
             for name, value in target.items() if name.startswith("model.layers.1.")}
    generator = torch.Generator().manual_seed(29)
    for name in ("enorm", "hnorm", "final_layernorm", "mtp_model_layer.ffn_out_norm"):
        draft[f"mtp.{name}.weight"] = torch.rand(8, generator=generator) + 0.5
    draft["mtp.eh_proj.weight"] = torch.randn(8, 16, generator=generator) * 0.2
    draft["embed_tokens.weight"] = torch.randn(16, 8, generator=generator) * 0.2
    draft["lm_head.weight"] = torch.randn(16, 8, generator=generator) * 0.2
    draft["target_final_norm.weight"] = target["model.norm.weight"]
    p = p / "mtp"
    p.mkdir()
    raw = dict(model_type="iquest_q1_mtp", hidden_size=8, vocab_size=16,
               num_target_layers=2, num_draft_slots=3, sliding_window=2,
               swa_rope_theta=2000.0, fp32_residual_connection=True,
               max_position_embeddings=32, target_config=config)
    (p / "config.json").write_text(json.dumps(raw))
    save_file(draft, p / "model.safetensors")
