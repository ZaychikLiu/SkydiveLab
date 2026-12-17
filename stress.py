"""Synthetic interior-tile retention test. Run with python3 stress.py (JAX only).

Each trial compares a clean 32 px RGB tile with a perturbed copy. A square
changes all channels by +/-delta before noise and 8-bit quantization. For
side=0 there is no target, so retention measures false positives. Forced
corner tiles and any downstream OCR or action policy are outside this test.
"""

import json
from itertools import product

import jax
import jax.numpy as jnp
from jax import random


SEED = 1218
Q = 0.05
PIXEL_THRESHOLD = 24
BATCH = 256
REPEATS = 8
TARGETS = [(0, 0), *product((1, 2, 4, 8), (8, 16, 24, 32, 64))]
CASES = [(side, delta, sigma) for sigma in (0, 2, 5) for side, delta in TARGETS]


def difference(x, y):
    """1 - mean RGB SSIM with population moments, in float32 on [0,255]."""
    x, y = (a.astype(jnp.float32).reshape(-1, 1024, 3) for a in (x, y))
    u, v = x.mean(1), y.mean(1)
    x, y = x - u[:, None], y - v[:, None]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    light = (2 * u * v + c1) / (u * u + v * v + c1)
    contrast = (2 * (x * y).mean(1) + c2) / ((x * x + y * y).mean(1) + c2)
    return 1 - (light * contrast).mean(1)


def trial_batch(args):
    key, case = args
    side, delta, sigma = case
    k_level, k_amp, k_tex, k_pos, k_sign, k_noise = random.split(key, 6)
    shape = (BATCH, 32, 32, 3)
    scalar = (BATCH, 1, 1, 1)
    # Flat to textured backgrounds, with headroom for either sign of change.
    level = random.uniform(k_level, (BATCH, 1, 1, 3), minval=96, maxval=159)
    amp = random.uniform(k_amp, scalar, maxval=24)
    texture = random.uniform(k_tex, shape, minval=-1, maxval=1)
    x = jnp.rint(level + amp * texture)
    top, left = random.randint(k_pos, (2, *scalar), 0, 33 - side)
    row = jnp.arange(32)[None, :, None, None] - top
    col = jnp.arange(32)[None, None, :, None] - left
    mask = (row >= 0) & (row < side) & (col >= 0) & (col < side)
    change = jnp.where(random.bernoulli(k_sign, shape=scalar), delta, -delta)
    noise = sigma * random.normal(k_noise, shape)
    y = jnp.clip(jnp.rint(x + mask * change + noise), 0, 255)
    ssim = difference(x, y) > Q
    pixel = jnp.abs(y - x).max(axis=(1, 2, 3)) >= PIXEL_THRESHOLD
    return jnp.stack((ssim.sum(), (ssim | pixel).sum()))


def main():
    # Fixed per-batch keys keep the trial set independent of local device count.
    devices = jax.local_devices()
    shards = min(len(devices), REPEATS)
    while REPEATS % shards:
        shards -= 1
    keys = random.split(random.PRNGKey(SEED), REPEATS * len(CASES))
    cases = jnp.tile(jnp.asarray(CASES, dtype=jnp.int32), (REPEATS, 1))
    run = jax.pmap(
        lambda k, c: jax.lax.map(trial_batch, (k, c)), devices=devices[:shards]
    )
    counts = run(keys.reshape(shards, -1, 2), cases.reshape(shards, -1, 3))
    counts = jax.device_get(counts).reshape(REPEATS, len(CASES), 2).sum(0)
    n = REPEATS * BATCH
    rows = []
    for (side, delta, sigma), (ssim, hybrid) in zip(CASES, counts.tolist()):
        if not 0 <= ssim <= hybrid <= n:
            raise ValueError("Invalid retention counts")
        if sigma == 0 and (
            (not side and hybrid) or (delta >= PIXEL_THRESHOLD and hybrid != n)
        ):
            raise ValueError("Clean control or inclusive pixel threshold failed")
        rows.append(
            dict(
                side=side,
                delta=delta,
                noise_sigma=sigma,
                ssim_kept=ssim,
                hybrid_kept=hybrid,
            )
        )
    print(
        json.dumps(
            dict(
                backend=devices[0].platform,
                devices_used=shards,
                jax_version=jax.__version__,
                seed=SEED,
                q=Q,
                pixel_threshold=PIXEL_THRESHOLD,
                n_per_case=n,
                total=n * len(CASES),
                rows=rows,
            ),
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
