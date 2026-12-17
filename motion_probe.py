"""Counterfactual stimuli for distinguishing fixed and displaced matching.

Purely offline. The displacement alternative has free motion vectors, so it
is an optimistic bound on savings, not a bitstream or an API measurement.
"""

import hashlib
import json
import numpy as np
from probe import distances, savings


def predictions(a, b):
    # Compare three vertical offsets. No wraparound correspondence is allowed.
    ds = []
    for shift in (-1, 0, 1):
        error = distances(np.roll(a, shift * 32, axis=0), b)
        if shift:
            error[0 if shift > 0 else -1, :] = np.inf
        ds.append(error)
    kept = np.min(ds, axis=0).ravel() > 0.05
    kept[[0, -1]] = True
    return {
        "fixed_saving": savings([a, b], 0.05),
        "motion_bound": kept.size * 6 // 5 - int(kept.sum()) * 6 // 5,
        "second_rgb_sha256": hashlib.sha256(b.tobytes()).hexdigest(),
    }


def run(seed=1218):
    rng = np.random.default_rng(seed)
    tiles = rng.integers(0, 256, (72, 32, 32, 3), dtype=np.uint8)

    def image(indices):
        return (
            tiles[indices].reshape(8, 8, 32, 32, 3).swapaxes(1, 2).reshape(256, 256, 3)
        )

    base = image(np.arange(64))
    scroll = image(np.arange(8, 72))
    mixed = image(rng.permutation(np.arange(8, 72)))
    assert np.array_equal(np.bincount(scroll.ravel()), np.bincount(mixed.ravel()))
    cases = {
        k: predictions(base, b)
        for k, b in [("static", base), ("scroll", scroll), ("permutation", mixed)]
    }
    if cases["scroll"]["motion_bound"] <= cases["permutation"]["motion_bound"]:
        raise ValueError("The probe must distinguish the two hypotheses")
    return dict(
        seed=seed,
        measured_online=False,
        first_rgb_sha256=hashlib.sha256(base.tobytes()).hexdigest(),
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
