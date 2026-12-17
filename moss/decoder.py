"""Single-stream MOSS-VL-Realtime text decoder. No remote checkpoint code."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from mapping import audit, LAYERS, SHARDS
from moss_jax import attend, rotate, layout, cross_layer

TEXT = "model.language_model."
TOKENIZER = "e7bbd0f9784004df51aca562befc3c7a8f294b4045aa8685536c35804c9aa493"


def load(root):
    from safetensors import safe_open
    from tokenizers import Tokenizer

    root = Path(root)
    audit(root)
    names = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights = {}
    for shard, expected in {**SHARDS, "tokenizer.json": TOKENIZER}.items():
        digest = hashlib.sha256()
        with (root / shard).open("rb") as fd:
            for chunk in iter(lambda: fd.read(8388608), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(shard)
        if shard == "tokenizer.json":
            continue
        with safe_open(str(root / shard), framework="flax") as data:
            for key in data.keys():
                if names[key] != shard:
                    raise ValueError(key)
                weights[key] = data.get_tensor(key)
        print("loaded", shard, flush=True)
    if weights.keys() != names.keys():
        raise ValueError("incomplete model")
    return weights, Tokenizer.from_file(str(root / "tokenizer.json"))


def norm(x, w):
    z = x.astype(jnp.float32)
    return z * jax.lax.rsqrt(jnp.mean(z * z, -1, keepdims=True) + 1e-6) * w


def project(x, w):
    return jnp.matmul(x.astype(jnp.bfloat16), w.T, preferred_element_type=jnp.float32)


@jax.jit
def self_layer(x, positions, offset, cache, w):
    z = norm(x, w["input_layernorm.weight"])

    def heads(k):
        y = project(z, w["self_attn." + k + "_proj.weight"]).reshape(
            1, z.shape[1], -1, 128
        )
        return (
            y
            if k == "v"
            else rotate(norm(y, w["self_attn." + k + "_norm.weight"]), positions)
        )

    q = heads("q")
    k, v = [
        jax.lax.dynamic_update_slice_in_dim(prev, heads(name), offset, axis=1)
        for prev, name in zip(cache, ("k", "v"))
    ]
    cut = offset + jnp.arange(1, x.shape[1] + 1, dtype=jnp.int32)[None]
    x = x + project(attend(q, k, v, cut).reshape(x.shape), w["self_attn.o_proj.weight"])
    z = norm(x, w["post_attention_layernorm.weight"])
    hidden = jax.nn.silu(project(z, w["mlp.gate_proj.weight"])) * project(
        z, w["mlp.up_proj.weight"]
    )
    return x + project(hidden, w["mlp.down_proj.weight"]), (k, v)


@jax.jit
def logits(x, scale, head):
    return project(norm(x[:, -1], scale), head)[0]


@jax.jit
def embed(table, tokens):
    return table[tokens].astype(jnp.float32)


@dataclass(frozen=True)
class State:
    position: int
    length: int
    seen: int
    kv: tuple


cross = jax.jit(cross_layer)


class Decoder:
    def __init__(self, w, text_capacity=256, vision_capacity=512, latest=False):
        self.span = 241 if latest else None
        self.embedding = w[TEXT + "embed_tokens.weight"]
        self.scale = w[TEXT + "norm.weight"]
        self.head = w["lm_head.weight"]
        self.layers = []
        for i in range(48):
            prefix = TEXT + f"layers.{i}."
            self.layers.append(
                {k[len(prefix) :]: v for k, v in w.items() if k.startswith(prefix)}
            )
        self.text_capacity = text_capacity
        self.vision_capacity = vision_capacity
        a = jnp.zeros((1, text_capacity, 8, 128), jnp.float32)
        b = jnp.zeros((1, vision_capacity, 8, 128), jnp.float32)
        self.initial = State(
            0, 0, 0, tuple((b, b) if i in LAYERS else (a, a) for i in range(48))
        )

    def step(self, state, tokens, frames=()):
        """Return all next-token scores and a new state. The old KV remains branchable."""
        if not tokens or state.length + len(tokens) > self.text_capacity:
            raise ValueError("invalid text length")
        tp, vp, cut, end = layout(
            tokens, [g for _, g in frames], state.position, state.seen
        )
        next_seen = state.seen + len(vp)
        if self.span is not None and any(len(a) != self.span for a, _ in frames):
            raise ValueError("latest mode requires uniform 241-token frames")
        if next_seen > self.vision_capacity:
            raise OverflowError("visual cache full")
        features = (
            np.concatenate([a for a, _ in frames])
            if frames
            else np.zeros((0, 4096), np.float32)
        )
        if features.shape != (len(vp), 4096):
            raise ValueError("visual layout mismatch")
        x = embed(self.embedding, np.asarray([tokens], np.int32))
        tp, vp, cut, visual = map(
            jax.device_put, (tp[None], vp[None], cut[None], features[None])
        )
        updated = []
        for i, w in enumerate(self.layers):
            if i in LAYERS:
                x, kv = cross(
                    x,
                    visual,
                    tp,
                    vp,
                    cut,
                    state.kv[i],
                    w,
                    np.int32(state.seen),
                    self.span,
                )
            else:
                x, kv = self_layer(x, tp, np.int32(state.length), state.kv[i], w)
            updated.append(kv)
        scores = np.asarray(logits(x, self.scale, self.head))
        if not np.isfinite(scores).all():
            raise FloatingPointError("invalid logits")
        return scores, State(end, state.length + len(tokens), next_seen, tuple(updated))
