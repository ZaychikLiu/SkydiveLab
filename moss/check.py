"""Run from this directory with python check.py [--torch] [--require-tpu]."""
import argparse
import json
import jax
import numpy as np
from moss_jax import IMAGE_PAD, attend, cross_layer, layout, rotate, stream_step


def numpy_attention(q, k, v, boundary):
    # Explicit slice per row provides a reference independent of padded softmax.
    out = np.zeros_like(q)
    for b, t in np.ndindex(boundary.shape):
        n = min(boundary[b, t], k.shape[1])
        if n <= 0:
            continue
        for h in range(q.shape[2]):
            g = h // (q.shape[2] // k.shape[2])
            scores = np.einsum("ij,j->i", k[b, :n, g], q[b, t, h], dtype=np.float64) / np.sqrt(q.shape[-1])
            prob = np.exp(scores - scores.max())
            out[b, t, h] = np.einsum("i,ij->j", prob / prob.sum(), v[b, :n, g])
    return out


def numpy_rotate(x, pos):
    phase = np.empty((*pos.shape[:-1], 64), np.float64)
    for i in range(64):
        axis = 1 if i in range(1, 60, 3) else 2 if i in range(2, 60, 3) else 0
        phase[..., i] = pos[..., axis] / 5000000 ** (i / 64)
    z = (x[..., :64] + 1j * x[..., 64:]) * np.exp(1j * phase[..., None, :])
    return np.concatenate((z.real, z.imag), -1)


def torch_layer(x, visual, tp, vp, boundary, weights, double=False):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    dtype = torch.float64 if double else torch.float32
    w = {k: torch.from_numpy(v).to(dtype) for k, v in weights.items()}

    def norm(x, name):
        return F.rms_norm(x, (x.size(-1),), w[name + ".weight"], eps=1e-6)

    def linear(x, name):
        return F.linear(x, w[name + ".weight"])

    def rope(x, pos):
        freq = torch.arange(0, 128, 2, dtype=dtype) / 128
        angles = torch.from_numpy(pos).to(dtype)[..., None] / (5000000 ** freq)
        theta = angles[:, :, 0].clone()
        for axis in (1, 2):
            theta[..., axis:60:3] = angles[:, :, axis, axis:60:3]
        theta = theta.repeat(1, 1, 2).unsqueeze(2)
        a, b = x.chunk(2, dim=-1)
        return x * theta.cos() + torch.cat((-b, a), -1) * theta.sin()

    x, visual = (torch.from_numpy(a).to(dtype) for a in (x, visual))
    q = linear(norm(x, "input_layernorm"), "cross_attn.q_proj").unflatten(-1, (-1, 128))
    k = linear(visual, "cross_attn.k_proj").unflatten(-1, (-1, 128))
    v = linear(visual, "cross_attn.v_proj").unflatten(-1, (-1, 128))
    q = rope(norm(q, "cross_attn.q_norm"), tp)
    k = rope(norm(k, "cross_attn.k_norm"), vp)
    mask = torch.arange(k.shape[1]) < torch.from_numpy(boundary)[:, None, :, None]
    repeat = q.shape[2] // k.shape[2]
    a = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.repeat_interleave(repeat, 2).transpose(1, 2),
        v.repeat_interleave(repeat, 2).transpose(1, 2), attn_mask=mask)
    valid = mask.any(-1).transpose(1, 2)
    x = x + valid * w["cross_attn_attn_gate"].tanh() * linear(
        a.transpose(1, 2).flatten(2), "cross_attn.o_proj")
    z = norm(x, "post_attention_layernorm")
    z = F.silu(linear(z, "mlp.gate_proj")) * linear(z, "mlp.up_proj")
    return (x + valid * w["cross_attn_mlp_gate"].tanh() * linear(z, "mlp.down_proj")).numpy()


def run(torch_check, checkpoint=None, index=2, diagnose=False):
    rng = np.random.default_rng(42)
    rand = lambda *shape: rng.standard_normal(shape, dtype=np.float32)
    errors = {}

    def compare(name, actual, expected, tol=3e-5):
        actual, expected = np.asarray(actual), np.asarray(expected)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tol, equal_nan=False)
        errors[name] = float(np.abs(actual - expected).max())

    q, k, v = rand(2, 6, 32, 128), rand(2, 9, 8, 128), rand(2, 9, 8, 128)
    bounds = np.int32([[-1, 0, 1, 3, 9, 90], [8, 2, 9, 1, 0, 4]])
    compare("prefix", jax.jit(attend)(q, k, v, bounds), numpy_attention(q, k, v, bounds))
    compare("empty", jax.jit(attend)(q, k[:, :0], v[:, :0], bounds), np.zeros_like(q), 0)
    pos = rng.integers(0, 80, (2, 6, 3), dtype=np.int32)
    compare("xrope", jax.jit(rotate)(q, pos), numpy_rotate(q, pos))

    # Text + first image, then generated token + wrapper + second image, then text alone.
    tokens = [11, IMAGE_PAD, 12, 13, 14, IMAGE_PAD, 15, 16]
    grids = [(1, 4, 6), (1, 2, 4)]
    tp, vp, b, end = layout(tokens, grids, start=2)
    np.testing.assert_array_equal(tp[:, 0], [2, 6, 7, 8, 9, 12, 13, 14])
    np.testing.assert_array_equal(b, [0, 7, 7, 7, 7, 10, 10, 10])
    np.testing.assert_array_equal(vp[[5, 6, 8, 9]], [[3, 4, 5], [6]*3, [10, 10, 11], [12]*3])
    if end != 15:
        raise AssertionError("wrong next position")
    d, f = (4096, 12288) if checkpoint else (512, 640)
    x, visual = rand(1, len(tp), d), rand(1, len(vp), d)
    if checkpoint:
        from mapping import load_layer
        weights = {k: np.array(v, dtype=np.float32)
                   for k, v in load_layer(checkpoint, index).items()}
    else:
        weights = {}
        for name, size in (("input_layernorm", d), ("post_attention_layernorm", d),
                           ("cross_attn.q_norm", 128), ("cross_attn.k_norm", 128)):
            weights[name + ".weight"] = 1 + 0.1 * rand(size)
        for name, i, o in (("cross_attn.q_proj", d, d), ("cross_attn.k_proj", d, 128),
                           ("cross_attn.v_proj", d, 128), ("cross_attn.o_proj", d, d),
                           ("mlp.up_proj", d, f), ("mlp.gate_proj", d, f), ("mlp.down_proj", f, d)):
            weights[name + ".weight"] = rand(o, i) / np.float32(i**0.5)
        for name in ("attn", "mlp"):
            weights["cross_attn_" + name + "_gate"] = np.array([0.6], np.float32)
    empty = np.zeros((1, 0, 8 if checkpoint else 1, 128), np.float32)
    layer = jax.jit(cross_layer)
    args = (tp[None], vp[None], b[None])
    full, goal = layer(x, visual, *args, (empty, empty), weights)
    compare("masked_identity", full[:, 0], x[:, 0], 0)
    cache, start, outputs = (empty, empty), 2, []
    for lo, hi, frames in [(0, 3, grids[:1]), (3, 7, grids[1:]), (7, 8, [])]:
        n = cache[0].shape[1]
        t, p, cut, start = layout(tokens[lo:hi], frames, start, n)
        y, cache = layer(x[:, lo:hi], visual[:, n:n+len(p)], t[None], p[None],
                         cut[None], cache, weights)
        outputs.append(y)
    compare("split", np.concatenate(outputs, 1), full)
    for name, actual, expected in zip(("k", "v"), cache, goal):
        compare(name, actual, expected)
    # Nonzero padding makes accidentally visible unused entries detectable.
    pad = np.full((1, 16, empty.shape[2], 128), 17, np.float32)
    state = (2, 0, (pad, pad))
    segments = []
    for lo, hi, frames, limit in [(0, 3, grids[:1], 7), (3, 7, grids[1:], 10),
                                    (7, 8, [], 10)]:
        y, state = stream_step(x[:, lo:hi], visual[:, state[1]:limit],
                               tokens[lo:hi], frames, state, weights)
        segments.append(y)
    compare("fixed", np.concatenate(segments, 1), full)
    if state[:2] != (end, len(vp)):
        raise AssertionError("bad final cache cursor")
    for name, actual, expected in zip(("k", "v"), state[2], goal):
        compare("fixed_" + name, actual[:, :len(vp)], expected)
        compare("padding_" + name, actual[:, len(vp):], pad[:, len(vp):], 0)
    try:
        stream_step(x[:, :3], visual[:, :7], tokens[:3], grids[:1], state, weights)
    except OverflowError:
        pass
    else:
        raise AssertionError("cache overflow accepted")
    visual2 = visual.copy()
    visual2[:, 7:] *= -1
    changed, _ = layer(x, visual2, *args, (empty, empty), weights)
    compare("no_leak", changed[:, :5], full[:, :5], 0)
    if np.allclose(changed[:, 5:], full[:, 5:]):
        raise AssertionError("new frame did not affect any visible output")
    if torch_check:
        host = torch_layer(x, visual, *args, weights)
        if diagnose:
            ref = torch_layer(x, visual, *args, weights, double=True)
            def stats(a, b):
                diff = np.abs(np.asarray(a, np.float64) - b)
                return dict(max_abs=float(diff.max()), above_limit=int((diff > 3e-5).sum()))
            print(json.dumps(dict(diagnostic=index, jax_vs_double=stats(full, ref),
                                  torch_vs_double=stats(host, ref), jax_vs_torch=stats(full, host),
                                  cache=errors)), flush=True)
            compare("torch64", full, ref)
        compare("torch", full, host)
    return dict(backend=jax.default_backend(), jax=jax.__version__,
                real_weights=bool(checkpoint), layer=index if checkpoint else None,
                synthetic_inputs=True, device=jax.devices()[0].device_kind,
                suffix_delta=float(np.abs(changed[:, 5:]-full[:, 5:]).max()), max_abs=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", action="store_true")
    parser.add_argument("--require-tpu", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--layers", type=int, nargs="+", default=[2])
    parser.add_argument("--diagnose", action="store_true")
    opts = parser.parse_args()
    if opts.diagnose and not opts.torch:
        parser.error("--diagnose requires --torch")
    if opts.require_tpu and jax.default_backend() != "tpu":
        parser.error("expected a TPU backend")
    if opts.checkpoint:
        from mapping import SHARDS, audit
        from pathlib import Path
        import hashlib
        mapping = audit(opts.checkpoint)[0]
        files = {name for i in opts.layers for name in mapping[i].values()}
        for shard in sorted(files):
            digest = hashlib.sha256()
            with (Path(opts.checkpoint) / shard).open("rb") as fd:
                for chunk in iter(lambda: fd.read(8388608), b""):
                    digest.update(chunk)
            if digest.hexdigest() != SHARDS[shard]:
                raise ValueError("unexpected checkpoint shard")
    elif opts.layers != [2]:
        parser.error("--layers requires --checkpoint")
    for index in opts.layers:
        print(json.dumps(run(opts.torch, opts.checkpoint, index, opts.diagnose), sort_keys=True), flush=True)
