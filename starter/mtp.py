"""BF16 recursive MTP starter for the pinned official iquest_q1_mtp release."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from starter.model import Checkpoint, Model, load_layer, rms_norm, validate_config


class DraftModel(Model):
    def __init__(self, directory, target_config, rank=0, world=1, device="cuda",
                 max_context=65536, dtype=torch.bfloat16):
        raw = json.loads((Path(directory) / "config.json").read_text())
        if raw.get("model_type") != "iquest_q1_mtp":
            raise ValueError("Expected the released iquest_q1_mtp recursive draft")
        if raw.get("target_config") != target_config:
            raise ValueError("Draft target_config does not match the target checkpoint")
        for key in ("hidden_size", "vocab_size"):
            if raw.get(key) != target_config[key]:
                raise ValueError(f"Draft {key} does not match target")
        if raw.get("num_target_layers") != target_config["num_hidden_layers"]:
            raise ValueError("Draft target layer count does not match")
        if raw.get("fp32_residual_connection") is not True:
            raise ValueError("Released MTP requires FP32 residual connections")
        if raw.get("inject_mid_layers") or raw.get("dflash_num_layers", 1) != 1:
            raise ValueError("Only one recursive draft layer without mid-layer injection is supported")
        if not isinstance(raw.get("num_draft_slots"), int) or raw["num_draft_slots"] < 1:
            raise ValueError("Draft must specify a positive num_draft_slots")
        if raw.get("block_size", raw["num_draft_slots"] + 1) != raw["num_draft_slots"] + 1:
            raise ValueError("Draft block_size must equal num_draft_slots + 1")
        if raw.get("sliding_window", 0) <= 0 or max_context > raw["max_position_embeddings"]:
            raise ValueError("Invalid draft window or context capacity")
        validate_config(target_config, world, max_context)
        self.config = c = dict(target_config, sliding_window=raw["sliding_window"],
                               swa_rope_theta=raw["swa_rope_theta"], logit_scale=1.0)
        self.rank, self.world, self.device, self.dtype = rank, world, device, dtype
        self.max_context, self.num_draft_slots = max_context, raw["num_draft_slots"]
        self.q_heads, self.kv_heads = c["num_attention_heads"] // world, c["num_key_value_heads"] // world
        self.types, self.fp32_residual = ["sliding_attention"], True
        h, d, vocab = c["hidden_size"], c["head_dim"], c["vocab_size"]
        source = Checkpoint(directory, device, dtype)

        def read(name, shape, dim=None, fp32=False, part=None):
            return source.read(name, shape, dim, rank, world, fp32, part)

        self.embedding = read("embed_tokens.weight", (vocab, h))
        self.head = read("lm_head.weight", (vocab, h), 0, fp32=True)
        self.norm = read("mtp.final_layernorm.weight", (h,), fp32=True)
        self.enorm = read("mtp.enorm.weight", (h,), fp32=True)
        self.hnorm = read("mtp.hnorm.weight", (h,), fp32=True)
        self.eh_proj = read("mtp.eh_proj.weight", (h, 2 * h), 1)
        self.layers = [load_layer(read, c, "mtp.mtp_model_layer.", dense=False, sandwich=True)]
        self.cache = [(torch.empty((max_context, self.kv_heads, d), device=device, dtype=dtype),
                       torch.empty((max_context, self.kv_heads, d), device=device, dtype=dtype))]
        self.reset()

    @torch.inference_mode()
    def forward_hidden(self, token_ids, previous_hidden):
        """Pair post-norm h[p] with token[p+1] at draft position p; recurse on output."""
        end = self.position + len(token_ids)
        if not len(token_ids) or end > self.max_context:
            raise ValueError("Empty draft input or context capacity exceeded")
        if tuple(previous_hidden.shape) != (len(token_ids), self.config["hidden_size"]):
            raise ValueError("One previous hidden state is required per draft input token")
        eps = self.config["rms_norm_eps"]
        embedding = F.embedding(torch.as_tensor(token_ids, device=self.device), self.embedding)
        combined = torch.cat((rms_norm(embedding, self.enorm, eps),
                              rms_norm(previous_hidden, self.hnorm, eps)), -1).to(self.dtype)
        width = self.eh_proj.shape[1]
        hidden = self.reduce(F.linear(combined[:, self.rank * width:(self.rank + 1) * width], self.eh_proj))
        hidden = self.layer_forward(hidden, 0, self.position)
        self.position = end
        return rms_norm(hidden, self.norm, eps).to(self.dtype)

    def forward(self, token_ids, previous_hidden):
        """Append paired inputs and return the last position's vocabulary logits."""
        return self.project(self.forward_hidden(token_ids, previous_hidden)[-1:])[0]
