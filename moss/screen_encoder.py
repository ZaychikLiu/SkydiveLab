"""Single-screen MOSS-VL-Realtime vision tower for revision 44c06696c7436d8b9f7dd0f21d5042c49218552c.

Only the fixed 640x384 PNG path is supported. The returned grid precedes
spatial merging, as required by moss_jax.layout. All weights are explicit
arguments, so a stream can reuse the compiled functions across frames.
"""

from functools import lru_cache
import io

import numpy as np
from PIL import Image

GRID = (1, 24, 40)
PATCH = 16
MERGE = 2
WIDTH = 1152
HEADS = 16
DIM = WIDTH // HEADS
DEPTH = 27
TAPS = (8, 16, 24)  # zero-based, after each residual block
TOKENS = GRID[1] * GRID[2]
MERGED = TOKENS // MERGE**2
FC = WIDTH * MERGE**2 * (1 + len(TAPS))
PREFIX = "model.visual."
SEP = "model.separator_token"


def _shapes():
    out = {SEP: (4096,), PREFIX + "pos_embed.weight": (2304, WIDTH),
           PREFIX + "patch_embed.proj.weight": (WIDTH, 3, 1, PATCH, PATCH),
           PREFIX + "patch_embed.proj.bias": (WIDTH,)}

    def add(name, size, inputs=None):
        out[PREFIX + name + ".weight"] = (size,) if inputs is None else (size, inputs)
        out[PREFIX + name + ".bias"] = (size,)

    for i in range(DEPTH):
        p = f"blocks.{i}."
        add(p + "norm1", WIDTH)
        add(p + "norm2", WIDTH)
        add(p + "attn.qkv", 3 * WIDTH, WIDTH)
        add(p + "attn.proj", WIDTH, WIDTH)
        add(p + "mlp.linear_fc1", 4304, WIDTH)
        add(p + "mlp.linear_fc2", WIDTH, 4304)
    for i in range(1 + len(TAPS)):
        add(f"merger.norms.{i}", WIDTH)
    add("merger.linear_fc1", FC, FC)
    add("merger.linear_fc2", 4096, FC)
    return out


WEIGHT_SHAPES = _shapes()
BLOCK_KEYS = tuple(k.removeprefix(PREFIX + "blocks.0.") for k in WEIGHT_SHAPES
                   if k.startswith(PREFIX + "blocks.0."))
MERGER_KEYS = tuple(k.removeprefix(PREFIX + "merger.") for k in WEIGHT_SHAPES
                    if k.startswith(PREFIX + "merger."))


def _patches(png):
    with Image.open(io.BytesIO(png), formats=["PNG"]) as image:
        if image.size != (640, 384) or getattr(image, "n_frames", 1) != 1:
            raise ValueError("Expected a single 640x384 PNG")
        pixels = np.asarray(image.convert("RGB"))
    # [block_y,block_x,inner_y,inner_x,channel,time=1,patch_y,patch_x].
    blocks = pixels.reshape(12, 2, 16, 20, 2, 16, 3)
    return blocks.transpose(0, 3, 1, 4, 6, 2, 5).reshape(TOKENS, 3 * PATCH**2)


def _position_tables():
    # The same merge-major permutation drives learned positions and 2D RoPE.
    by, bx, iy, ix = np.indices((12, 20, 2, 2)).reshape(4, -1)
    row, col = by * 2 + iy, bx * 2 + ix
    y = np.linspace(0, 47, GRID[1], dtype=np.float32)[row]
    x = np.linspace(0, 47, GRID[2], dtype=np.float32)[col]
    lo_y, lo_x = y.astype(np.int32), x.astype(np.int32)
    hi_y, hi_x = np.minimum(lo_y + 1, 47), np.minimum(lo_x + 1, 47)
    dy, dx = y - lo_y.astype(np.float32), x - lo_x.astype(np.float32)
    index = np.stack((lo_y*48 + lo_x, lo_y*48 + hi_x, hi_y*48 + lo_x, hi_y*48 + hi_x))
    coeff = np.stack(((1-dy)*(1-dx), (1-dy)*dx, dy*(1-dx), dy*dx))
    inv = np.power(10000., -np.arange(0, DIM//2, 2, dtype=np.float32) / (DIM//2))
    angle = np.stack((row, col), axis=-1).astype(np.float32)[:, :, None] * inv
    angle = angle.reshape(TOKENS, 1, DIM // 2)
    return index, coeff[:, :, None], np.cos(angle), np.sin(angle)


@lru_cache(maxsize=1)
def _kernels():
    import jax
    import jax.numpy as jnp

    index, coeff, cosine, sine = _position_tables()

    def dot(x, y):
        return jnp.matmul(x.astype(jnp.bfloat16), y.astype(jnp.bfloat16),
                          preferred_element_type=jnp.float32)

    def dense(x, w, key):
        return dot(x, w[key + ".weight"].T) + w[key + ".bias"].astype(jnp.float32)

    def norm(x, w, key):
        x = x - x.mean(-1, keepdims=True)
        x = x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6)
        return x * w[key + ".weight"].astype(jnp.float32) + w[key + ".bias"].astype(jnp.float32)

    @jax.jit
    def embed(patches, kernel, bias, pos):
        # A non-overlapping Conv3d with temporal_patch_size=1 is a patch projection.
        pixels = patches.astype(jnp.float32) / 127.5 - 1
        x = dot(pixels, kernel.reshape(WIDTH, -1).T) + bias.astype(jnp.float32)
        learned = (pos[index].astype(jnp.float32) * coeff).sum(0)
        return x + learned

    def rotate(x):
        a, b = jnp.split(x, 2, axis=-1)
        return jnp.concatenate((a*cosine - b*sine, b*cosine + a*sine), axis=-1)

    @jax.jit
    def block(x, w):
        fused = dense(norm(x, w, "norm1"), w, "attn.qkv")
        q, k, v = fused.reshape(TOKENS, 3, HEADS, DIM).transpose(1, 0, 2, 3)
        q = rotate(q).transpose(1, 0, 2)
        k = rotate(k).transpose(1, 2, 0)
        scores = dot(q, k) * (DIM ** -0.5)
        # One image, no padding and no causal mask.
        attended = dot(jax.nn.softmax(scores, -1), v.transpose(1, 0, 2))
        x = x + dense(attended.transpose(1, 0, 2).reshape(TOKENS, WIDTH), w, "attn.proj")
        mlp = dense(norm(x, w, "norm2"), w, "mlp.linear_fc1")
        return x + dense(jax.nn.gelu(mlp, approximate=True), w, "mlp.linear_fc2")

    @jax.jit
    def merge(features, w, separator):
        # Normalize levels independently, concatenate channels per patch, then
        # flatten four consecutive patches. The merger uses exact GELU.
        levels = [norm(x, w, f"norms.{i}") for i, x in enumerate(features)]
        fused = jnp.concatenate(levels, axis=-1).reshape(MERGED, FC)
        hidden = jax.nn.gelu(dense(fused, w, "linear_fc1"), approximate=False)
        y = dense(hidden, w, "linear_fc2")
        return jnp.concatenate((y, separator.astype(jnp.float32)[None]), axis=0)

    return embed, block, merge


def encode(png: bytes, weights: dict) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return float32 [241,4096] including the learned separator and (1,24,40)."""
    patches = _patches(png)
    for name, shape in WEIGHT_SHAPES.items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"Missing or incompatible {name}, expected {shape}")
    embed, block, merge = _kernels()
    x = embed(patches, weights[PREFIX + "patch_embed.proj.weight"],
              weights[PREFIX + "patch_embed.proj.bias"], weights[PREFIX + "pos_embed.weight"])
    taps = []
    for i in range(DEPTH):
        prefix = f"{PREFIX}blocks.{i}."
        x = block(x, {name: weights[prefix + name] for name in BLOCK_KEYS})
        if i in TAPS:
            taps.append(x)
    merger = {name: weights[PREFIX + "merger." + name] for name in MERGER_KEYS}
    result = np.asarray(merge((x, *taps), merger, weights[SEP]), dtype=np.float32)
    if result.shape != (241, 4096) or not np.isfinite(result).all():
        raise ValueError("Invalid visual embedding")
    return result, GRID
