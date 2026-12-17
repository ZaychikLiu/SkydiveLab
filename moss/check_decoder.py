"""Independent host checks for BF16 projection, causal order and immutable branches."""

import numpy as np
import torch
import torch.nn.functional as F
import jax.numpy as jnp
from decoder import self_layer
from check import numpy_rotate


def run():
    rng = np.random.default_rng(660)
    torch.set_num_threads(1)
    x = rng.standard_normal((1, 7, 256), dtype=np.float32)
    pos = np.repeat(
        np.array([0, 1, 2, 23, 24, 25, 26], np.int32)[None, :, None], 3, axis=-1
    )
    w = {}
    for name, size in (
        ("input_layernorm", 256),
        ("post_attention_layernorm", 256),
        ("self_attn.q_norm", 128),
        ("self_attn.k_norm", 128),
    ):
        w[name + ".weight"] = jnp.ones(size, jnp.bfloat16)
    for key, out, inp in (
        ("self_attn.q", 256, 256),
        ("self_attn.k", 128, 256),
        ("self_attn.v", 128, 256),
        ("self_attn.o", 256, 256),
        ("mlp.gate", 384, 256),
        ("mlp.up", 384, 256),
        ("mlp.down", 256, 384),
    ):
        w[key + "_proj.weight"] = jnp.asarray(
            rng.standard_normal((out, inp)) * 0.01, jnp.bfloat16
        )
    pad = jnp.full((1, 16, 1, 128), 3.0, jnp.float32)
    empty = (pad, pad)
    full, _ = self_layer(x, pos, 0, empty, w)
    first, state = self_layer(x[:, :3], pos[:, :3], 0, empty, w)
    y, next_state = self_layer(x[:, 3:], pos[:, 3:], 3, state, w)
    alt, _ = self_layer(-x[:, 3:], pos[:, 3:], 3, state, w)
    assert np.max(np.abs(alt - y)) > 0.1
    for old, new in zip(state, next_state):
        np.testing.assert_array_equal(old[:, 3:], pad[:, 3:])
        np.testing.assert_array_equal(old[:, :3], new[:, :3])
        np.testing.assert_array_equal(new[:, 7:], pad[:, 7:])
    np.testing.assert_allclose(
        np.concatenate([first, y], axis=1), full, atol=1e-5, rtol=0
    )

    def linear(a, name):
        weight = torch.tensor(np.asarray(w[name + "_proj.weight"], dtype=np.float32))
        return F.linear(a.bfloat16().float(), weight)

    def norm(a):
        return F.rms_norm(a, (a.shape[-1],), eps=1e-6)

    z = norm(torch.tensor(x))

    def qk(name):
        raw = norm(linear(z, "self_attn." + name).view(1, 7, -1, 128))
        return torch.tensor(numpy_rotate(raw.numpy(), pos)).float().transpose(1, 2)

    v = linear(z, "self_attn.v").unsqueeze(1)
    a = F.scaled_dot_product_attention(
        qk("q"), qk("k").repeat(1, 2, 1, 1), v.repeat(1, 2, 1, 1), is_causal=True
    )
    r = torch.tensor(x) + linear(a.transpose(1, 2).reshape(1, 7, 256), "self_attn.o")
    h = norm(r)
    ref = r + linear(F.silu(linear(h, "mlp.gate")) * linear(h, "mlp.up"), "mlp.down")
    err = float(np.max(np.abs(ref.numpy() - np.asarray(full))))
    np.testing.assert_allclose(full, ref.numpy(), atol=0.0005, rtol=0)
    from decoder import Decoder, State
    from moss_jax import IMAGE_PAD

    # Tiny head without transformer layers exercises the full state bookkeeping.
    model = Decoder.__new__(Decoder)
    model.text_capacity, model.vision_capacity = 8, 512
    model.layers = []
    model.span = 241
    model.embedding = jnp.ones((IMAGE_PAD + 1, 2), jnp.bfloat16)
    model.head = jnp.ones((2, 2), jnp.bfloat16)
    model.scale = jnp.ones(2)
    picture = (np.zeros((241, 4096), np.float32), (1, 24, 40))
    initial = State(0, 0, 0, ())
    _, one = model.step(initial, [IMAGE_PAD], [picture])
    _, two = model.step(one, [12, IMAGE_PAD], [picture])
    _, three = model.step(two, [13])
    assert (initial.seen, one.seen, two.seen, three.seen) == (0, 241, 482, 482)
    try:
        model.step(three, [IMAGE_PAD], [picture])
    except OverflowError:
        pass
    else:
        raise AssertionError("overflow allowed")
    from moss_jax import attend

    q = jnp.zeros((1, 3, 1, 128))
    k = jnp.zeros((1, 4, 1, 128))
    v = jnp.broadcast_to(jnp.array([2.0, 2.0, 7.0, 7.0])[None, :, None, None], k.shape)
    bounds = jnp.array([[0, 2, 4]], jnp.int32)
    np.testing.assert_allclose(attend(q, k, v, bounds, 2)[0, :, 0, 0], [0, 2, 7])
    np.testing.assert_allclose(attend(q, k, v, bounds)[0, :, 0, 0], [0, 2, 4.5])
    print("max_abs", err)


if __name__ == "__main__":
    run()
