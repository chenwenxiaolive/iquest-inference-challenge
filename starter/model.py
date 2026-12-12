"""Readable Torch IQuest-Q1 model, adapted from OpenRT (see NOTICE).

Modified standalone implementation: no optimized OpenRT kernels, folded scales,
graphs, fused collectives, or speculative decoder. Each rank owns a shard of
every expert, attention heads and the vocabulary projection.
"""

import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open


def rms_norm(x, weight, eps):
    value = x.float()
    return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)


def rope(x, positions, rotary_dim, theta):
    inverse = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, device=x.device).float() / rotary_dim))
    angles = positions.float()[:, None] * inverse
    angles = torch.cat((angles, angles), -1)
    cosine, sine = angles.cos().to(x.dtype)[:, None], angles.sin().to(x.dtype)[:, None]
    rotated, tail = x[..., :rotary_dim], x[..., rotary_dim:]
    half = rotary_dim // 2
    perpendicular = torch.cat((-rotated[..., half:], rotated[..., :half]), -1)
    return torch.cat((rotated * cosine + perpendicular * sine, tail), -1)


def attention(q, k, v, q_positions, k_positions, window, sink, scale):
    """FP32 softmax, partial GQA, and an always-visible learned K / zero V sink."""
    allowed = k_positions[None, :] <= q_positions[:, None]
    if window is not None:
        allowed &= k_positions[None, :] > q_positions[:, None] - window
    if sink is not None:
        k = torch.cat((sink[None].to(k.dtype), k))
        v = torch.cat((torch.zeros_like(sink[None], dtype=v.dtype), v))
        allowed = torch.cat((torch.ones_like(allowed[:, :1]), allowed), -1)
    repeat = q.shape[1] // k.shape[1]
    q = q.transpose(0, 1).float()
    k = k.transpose(0, 1).repeat_interleave(repeat, 0).float()
    v = v.transpose(0, 1).repeat_interleave(repeat, 0).float()
    scores = (q @ k.transpose(-1, -2)) * scale
    probabilities = scores.masked_fill(~allowed[None], -torch.inf).softmax(-1)
    return (probabilities @ v).transpose(0, 1)


class Checkpoint:
    """Read only the needed TP slice, including each half of fused expert FC."""

    def __init__(self, directory, device, dtype):
        self.directory, self.device, self.dtype = Path(directory), device, dtype
        index = self.directory / "model.safetensors.index.json"
        if index.exists():
            self.files = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.directory / "model.safetensors", framework="pt") as source:
                self.files = {name: "model.safetensors" for name in source.keys()}

    def read(self, name, shape, dim=None, rank=0, world=1, fp32=False, part=None):
        if name not in self.files:
            raise ValueError(f"Missing checkpoint tensor: {name}")
        filename = Path(self.files[name])
        if filename.is_absolute() or ".." in filename.parts:
            raise ValueError("Checkpoint index must use relative shard paths")
        # Explicitly supplied snapshot directories may use symlinks to cached blobs.
        path = self.directory / filename
        with safe_open(path, framework="pt", device="cpu") as source:
            tensor = source.get_slice(name)
            if tuple(tensor.get_shape()) != tuple(shape):
                raise ValueError(f"Wrong shape for {name}: {tensor.get_shape()} != {shape}")
            if self.dtype == torch.bfloat16 and tensor.get_dtype() != "BF16":
                raise ValueError(f"BF16 starter requires BF16 source weights: {name}")
            slices = [slice(None)] * len(shape)
            if dim is not None:
                start, end = part if part is not None else (0, shape[dim])
                size = (end - start) // world
                if (end - start) % world:
                    raise ValueError(f"Cannot shard {name} into {world} parts")
                slices[dim] = slice(start + rank * size, start + (rank + 1) * size)
            return tensor[tuple(slices)].to(device=self.device, dtype=torch.float32 if fp32 else self.dtype).contiguous()


def validate_config(c, world, max_context):
    if c.get("model_type") != "iquest_q1":
        raise ValueError("This starter supports model_type=iquest_q1 only")
    for key in ("use_over_encoding", "no_rope_layers", "shared_kv_num_layers", "tie_word_embeddings", "attention_bias"):
        if c.get(key):
            raise ValueError(f"Unsupported checkpoint feature: {key}")
    if c.get("hidden_act", "silu") != "silu" or c.get("moe_router_dtype", "fp32") != "fp32":
        raise ValueError("Expected SiLU and FP32 router")
    if not c.get("enable_lm_head_fp32", True):
        raise ValueError("Expected an FP32 output projection")
    if max_context > c["max_position_embeddings"]:
        raise ValueError("Requested context exceeds checkpoint limit")
    for key in ("num_attention_heads", "num_key_value_heads", "intermediate_size", "dense_intermediate_size", "vocab_size"):
        if c[key] % world:
            raise ValueError(f"{key} must divide evenly across TP ranks")
    if c["num_attention_heads"] % c["num_key_value_heads"]:
        raise ValueError("Invalid GQA head ratio")
    if not 0 < c["rotary_dim"] <= c["head_dim"] or c["rotary_dim"] % 2:
        raise ValueError("Invalid rotary dimension")
    types = (["full_attention"] * c["num_hidden_layers"] if not c.get("use_hybrid_layers") else
             c["first_layers_types"] + c["hybrid_layers_types_block"] * c["num_hybrid_layers_block"] + c["last_layers_types"])
    if len(types) != c["num_hidden_layers"] or set(types) - {"full_attention", "sliding_attention"}:
        raise ValueError("Invalid hybrid attention layer table")
    if "sliding_attention" in types and c.get("sliding_window", 0) <= 0:
        raise ValueError("Sliding attention requires a positive window")
    return types


def load_layer(read, c, p, *, dense, sandwich):
    """One checkpoint decoder layer; shared by the target and recursive draft."""
    h, d, e, inter = (c[k] for k in ("hidden_size", "head_dim", "num_experts", "intermediate_size"))
    dense_size = c["dense_intermediate_size"]
    layer = {}
    for name in ("attention_norm", "attn_out_norm", "feed_forward_norm"):
        layer[name] = read(p + name + ".weight", (h,), fp32=True)
    if sandwich:
        layer["ffn_out_norm"] = read(p + "ffn_out_norm.weight", (h,), fp32=True)
    for name, heads in (("q", c["num_attention_heads"]), ("k", c["num_key_value_heads"]), ("v", c["num_key_value_heads"])):
        layer[name] = read(p + f"self_attn.{name}_proj.weight", (heads * d, h), 0)
    layer["o"] = read(p + "self_attn.o_proj.weight", (h, c["num_attention_heads"] * d), 1)
    for name in ("q_norm", "k_norm"):
        layer[name] = read(p + "self_attn." + name + ".weight", (d,), fp32=True)
    layer["sink"] = read(p + "self_attn.sink_k", (c["num_key_value_heads"], d), 0) if c.get("enable_sink_attention") else None
    if dense:
        layer["gate"] = read(p + "mlp.gate_proj.weight", (dense_size, h), 0)
        layer["up"] = read(p + "mlp.up_proj.weight", (dense_size, h), 0)
        layer["down"] = read(p + "mlp.down_proj.weight", (h, dense_size), 1)
    else:
        layer["router"] = read(p + "mlp.router.weight", (e, h), fp32=True)
        layer["gate"] = read(p + "mlp.experts.fc", (e, 2 * inter, h), 1, part=(0, inter))
        layer["up"] = read(p + "mlp.experts.fc", (e, 2 * inter, h), 1, part=(inter, 2 * inter))
        layer["down"] = read(p + "mlp.experts.proj", (e, h, inter), 2)
    return layer


class Model:
    def __init__(self, directory, rank=0, world=1, device="cuda", max_context=65536, dtype=torch.bfloat16):
        self.config = c = json.loads((Path(directory) / "config.json").read_text())
        self.types = validate_config(c, world, max_context)
        self.rank, self.world, self.device, self.dtype = rank, world, device, dtype
        self.max_context = max_context
        self.q_heads, self.kv_heads = c["num_attention_heads"] // world, c["num_key_value_heads"] // world
        h, d, e, inter, dense, vocab = (c[k] for k in ("hidden_size", "head_dim", "num_experts", "intermediate_size", "dense_intermediate_size", "vocab_size"))
        source = Checkpoint(directory, device, dtype)

        def read(name, shape, dim=None, fp32=False, part=None):
            return source.read(name, shape, dim, rank, world, fp32, part)

        self.embedding = read("model.embed_tokens.weight", (vocab, h))
        self.norm = read("model.norm.weight", (h,), fp32=True)
        self.head = read("lm_head.weight", (vocab, h), 0, fp32=True)
        self.layers = [load_layer(read, c, f"model.layers.{i}.",
                                  dense=i in c["mlp_only_layers"], sandwich=i == 0)
                       for i in range(c["num_hidden_layers"])]
        self.fp32_residual = False
        # Contiguous caches keep the starter simple. SWA reads only its visible
        # window. No old slots are readable after reset, even without zeroing.
        self.cache = [(torch.empty((max_context, self.kv_heads, d), device=device, dtype=dtype),
                       torch.empty((max_context, self.kv_heads, d), device=device, dtype=dtype))
                      for _ in self.layers]
        self.reset()

    def reset(self):
        self.position = 0

    def reduce(self, value):
        if self.world > 1:
            dist.all_reduce(value)
        return value

    def mlp(self, x, layer):
        if "router" not in layer:
            return F.linear(F.silu(F.linear(x, layer["gate"])) * F.linear(x, layer["up"]), layer["down"])
        logits = F.linear(x.float(), layer["router"])
        values, indices = logits.topk(self.config["num_experts_per_tok"], dim=-1)
        weights = values.softmax(-1)
        out = torch.zeros_like(x, dtype=torch.float32)
        for expert in indices.unique(sorted=True).tolist():
            rows, choices = (indices == expert).nonzero(as_tuple=True)
            inputs = x[rows]
            hidden = F.silu(F.linear(inputs, layer["gate"][expert])) * F.linear(inputs, layer["up"][expert])
            value = F.linear(hidden, layer["down"][expert])
            out.index_add_(0, rows, value.float() * weights[rows, choices, None])
        return out.to(x.dtype)

    def truncate(self, position):
        """Discard speculative suffixes; subsequent writes replace every discarded slot."""
        if not 0 <= position <= self.position:
            raise ValueError("Cache rewind must stay within its live prefix")
        self.position = position

    def layer_forward(self, x, i, start):
        c, layer = self.config, self.layers[i]
        end = start + len(x)
        positions = torch.arange(start, end, device=self.device)
        norm = lambda value, weight: rms_norm(value, weight, c["rms_norm_eps"])
        normalized = norm(x, layer["attention_norm"])
        q = norm(F.linear(normalized, layer["q"]).view(-1, self.q_heads, c["head_dim"]), layer["q_norm"])
        k = norm(F.linear(normalized, layer["k"]).view(-1, self.kv_heads, c["head_dim"]), layer["k_norm"])
        v = F.linear(normalized, layer["v"]).view(-1, self.kv_heads, c["head_dim"])
        window = c["sliding_window"] if self.types[i] == "sliding_attention" else None
        theta = c["swa_rope_theta"] if window else c["rope_theta"]
        q, k = rope(q, positions, c["rotary_dim"], theta), rope(k, positions, c["rotary_dim"], theta)
        cache_k, cache_v = self.cache[i]
        cache_k[start:end], cache_v[start:end] = k, v
        lo = max(0, start - window + 1) if window else 0
        attended = attention(q, cache_k[lo:end], cache_v[lo:end], positions,
                             torch.arange(lo, end, device=self.device), window, layer["sink"],
                             c.get("softmax_scale") or c["head_dim"] ** -0.5).to(x.dtype)
        projected = self.reduce(F.linear(attended.reshape(len(x), -1), layer["o"]))
        a_scale = c.get("first_layer_attn_out_scale", 1.0) if i == 0 else c.get("attn_out_scale", 1.0)
        f_scale = c.get("first_layer_ffn_out_scale", 1.0) if i == 0 else c.get("ffn_out_scale", 1.0)
        # Non-first layers deliberately use the normalized residual base.
        residual = x.float() if self.fp32_residual else x
        x = (residual if i == 0 else normalized) + norm(projected, layer["attn_out_norm"]) * a_scale
        mlp = self.reduce(self.mlp(norm(x, layer["feed_forward_norm"]).to(self.dtype), layer))
        if i == 0:
            mlp = norm(mlp, layer["ffn_out_norm"])
        x = x + mlp * f_scale
        return x

    @torch.inference_mode()
    def forward_hidden(self, token_ids):
        """Append tokens and return every post-final-norm state for MTP verification."""
        start, end = self.position, self.position + len(token_ids)
        if not len(token_ids) or end > self.max_context:
            raise ValueError("Empty input or context capacity exceeded")
        x = F.embedding(torch.as_tensor(token_ids, device=self.device), self.embedding) * self.config.get("embed_scale", 1.0)
        for i in range(len(self.layers)):
            x = self.layer_forward(x, i, start)
        self.position = end
        return rms_norm(x, self.norm, self.config["rms_norm_eps"]).to(self.dtype)

    @torch.inference_mode()
    def project(self, hidden):
        logits = F.linear(hidden.float(), self.head) * self.config.get("logit_scale", 1.0)
        if self.world > 1:
            pieces = [torch.empty_like(logits) for _ in range(self.world)]
            dist.all_gather(pieces, logits)
            logits = torch.cat(pieces, -1)
        return logits

    def forward(self, token_ids):
        return self.project(self.forward_hidden(token_ids)[-1:])[0]
