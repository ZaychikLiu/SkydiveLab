"""Dense MOSS-VL-Realtime cross-layer reference. Host layout + JAX kernels."""
import jax
import jax.numpy as jnp
import numpy as np

IMAGE_PAD = 151655


def layout(tokens, grids, start=0, cached=0):
    """One unpadded realtime segment. grids are (t,h,w) before 2x2 merging."""
    if start < 0 or cached < 0 or len(grids) != sum(t == IMAGE_PAD for t in tokens):
        raise ValueError("invalid offsets or image count")
    text, vision, prefix = [], [], []
    frames = iter(grids)
    for token in tokens:
        if token == IMAGE_PAD:
            t, h, w = next(frames)
            if t != 1 or min(h, w) < 2 or h % 2 or w % 2:
                raise ValueError("expected a single frame with even positive grid dimensions")
            h, w = h // 2, w // 2
            vision.extend((start, start + y, start + x) for y in range(h) for x in range(w))
            start += max(h, w)
            vision.append((start,) * 3)
        text.append((start,) * 3)
        prefix.append(cached + len(vision))
        start += 1
    return (np.asarray(text, np.int32).reshape(-1, 3),
            np.asarray(vision, np.int32).reshape(-1, 3),
            np.asarray(prefix, np.int32), start)


def rotate(x, pos):
    """x [B,T,H,128], pos [B,T,3]. Split halves pair i with i+64."""
    if x.shape[-1] != 128 or pos.shape != (*x.shape[:2], 3):
        raise ValueError("expected head_dim=128 and one THW triplet per token")
    i = jnp.arange(64)
    axis = jnp.where(i < 60, i % 3, 0)
    inv = jnp.asarray(np.power(5_000_000.0, -np.arange(64) / 64), dtype=jnp.float32)
    angle = jnp.take(pos, axis, axis=-1).astype(jnp.float32) * inv
    c, s = (f(angle)[..., None, :].astype(x.dtype) for f in (jnp.cos, jnp.sin))
    a, b = jnp.split(x, 2, -1)
    return jnp.concatenate((a * c - b * s, b * c + a * s), -1)


def attend(q, k, v, boundary, span=None):
    """[B,T,H,D] GQA. boundary[b,t] counts visible keys, separator included."""
    b, t, h, d = q.shape
    n, groups = k.shape[1:3]
    if (k.shape != v.shape or k.shape[0] != b or k.shape[-1] != d
            or h % groups or boundary.shape != (b, t) or boundary.dtype != jnp.int32):
        raise ValueError("incompatible key/value or prefix geometry")
    if n == 0:
        return jnp.zeros_like(q)
    qg = q.astype(jnp.float32).reshape(b, t, groups, h // groups, d)
    dot = jax.lax.Precision.HIGHEST
    scores = jnp.einsum("btgrd,bngd->btgrn", qg, k.astype(jnp.float32),
                        precision=dot) * d**-0.5
    valid = jnp.arange(n) < jnp.clip(boundary, 0, n)[..., None, None, None]
    if span is not None:
        valid = valid & (jnp.arange(n) >= (boundary - span)[..., None, None, None])
    scores = jnp.where(valid, scores, jnp.finfo(scores.dtype).min)
    prob = jnp.where(valid, jax.nn.softmax(scores, axis=-1), 0)
    return jnp.einsum("btgrn,bngd->btgrd", prob, v.astype(jnp.float32),
                      precision=dot).reshape(q.shape).astype(q.dtype)


def cross_layer(x, new_visual, text_pos, visual_pos, boundary, cache, weights, offset=None, span=None):
    """One decoder cross layer. weights use HF suffixes and [out,in] matrices.
    Omit offset for dense replay. Use stream_step to check fixed-cache writes.
    """
    def norm(a, name):
        z = a.astype(jnp.float32)
        scale = jax.lax.rsqrt(jnp.mean(z * z, axis=-1, keepdims=True) + 1e-6)
        return (z * scale).astype(a.dtype) * weights[name + ".weight"]

    def linear(a, name):
        return jnp.matmul(a, weights[name + ".weight"].T, precision=jax.lax.Precision.HIGHEST)

    def heads(a, name):
        y = linear(a, "cross_attn." + name + "_proj")
        return y.reshape(*a.shape[:2], y.shape[-1] // 128, 128)

    def residual(a, update, gate):
        factor = jnp.tanh(weights["cross_attn_" + gate + "_gate"])
        return a + jnp.where(boundary[..., None] > 0, factor * update, 0)

    q = rotate(norm(heads(norm(x, "input_layernorm"), "q"), "cross_attn.q_norm"), text_pos)
    fresh_k = rotate(norm(heads(new_visual, "k"), "cross_attn.k_norm"), visual_pos)
    fresh_v = heads(new_visual, "v")
    if offset is None:
        k = jnp.concatenate((cache[0], fresh_k), axis=1)
        v = jnp.concatenate((cache[1], fresh_v), axis=1)
    elif new_visual.shape[1]:
        k = jax.lax.dynamic_update_slice_in_dim(cache[0], fresh_k, offset, axis=1)
        v = jax.lax.dynamic_update_slice_in_dim(cache[1], fresh_v, offset, axis=1)
    else:
        k, v = cache
    a = attend(q, k, v, boundary, span).reshape(x.shape)
    x = residual(x, linear(a, "cross_attn.o_proj"), "attn")
    z = norm(x, "post_attention_layernorm")
    mlp = jax.nn.silu(linear(z, "mlp.gate_proj")) * linear(z, "mlp.up_proj")
    return residual(x, linear(mlp, "mlp.down_proj"), "mlp"), (k, v)


_fixed_layer = jax.jit(cross_layer)


def stream_step(x, visual, tokens, grids, state, weights):
    """Single-stream cache state = (next position, used KV slots, (K, V))."""
    start, used, cache = state
    if x.shape[:2] != (1, len(tokens)) or not len(tokens):
        raise ValueError("expected one nonempty segment")
    if cache[0].shape != cache[1].shape or cache[0].shape[0] != 1:
        raise ValueError("inconsistent cache geometry")
    tp, vp, cuts, end = layout(tokens, grids, start, used)
    if visual.shape != (1, len(vp), x.shape[-1]):
        raise ValueError("visual count or width differs from layout")
    next_used = used + len(vp)
    # XLA silently clamps out-of-range dynamic_update_slice offsets.
    if next_used > cache[0].shape[1]:
        raise OverflowError("visual bucket exhausted")
    y, updated = _fixed_layer(x, visual, tp[None], vp[None], cuts[None],
                              cache, weights, np.int32(used))
    return y, (end, next_used, updated)
