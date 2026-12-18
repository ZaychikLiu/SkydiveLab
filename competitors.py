"""Compare pairing and displacement rules on archived video usage deltas."""

from functools import lru_cache
import hashlib
import json
import sys

import numpy as np

from extended import replay
from probe import distances


def fingerprint(images):
    h = hashlib.sha256()
    for image in images:
        h.update(str(image.shape).encode())
        h.update(image.tobytes())
    return h.hexdigest()


def displaced(a, b, axis):
    # Pad before shifting so partial edge tiles retain the original geometry.
    pad = [(0, -n % 32) for n in a.shape[:2]] + [(0, 0)]
    a, b = np.pad(a, pad), np.pad(b, pad)
    result = []
    for shift in (-1, 1):
        error = distances(np.roll(a, shift * 32, axis=axis), b)
        edge = 0 if shift > 0 else -1
        error.swapaxes(0, axis)[edge] = np.inf
        result.append(error)
    return np.minimum(*result)


def predict(images, q):
    @lru_cache(None)
    def costs(i):
        a, b = images[i : i + 2]
        d = distances(a, b)
        v, h = (np.minimum(d, displaced(a, b, axis)) for axis in (0, 1))
        return dict(same=d, vertical=v, horizontal=h, cross=np.minimum(v, h))

    def run(kind, fixed=False, protect=True):
        total = i = 0
        while i + 1 < len(images):
            gain = 0
            if images[i].shape == images[i + 1].shape:
                keep = costs(i)[kind].ravel() > q
                if protect:
                    keep[[0, -1]] = True
                gain = keep.size * 6 // 5 - int(keep.sum()) * 6 // 5
            total += gain
            i += 2 if fixed or gain else 1
        return total

    return dict(
        **{k: run(k) for k in ("same", "vertical", "horizontal", "cross")},
        fixed_pairs=run("same", fixed=True),
        no_corners=run("same", protect=False),
    )


class Comparison:
    def __init__(self):
        self.inputs = {}
        self.rows = []

    def record(self, label, request, images):
        request = dict(request)
        request["input"] = [
            {k: v for k, v in item.items() if k != "compression"}
            if item.get("type") == "video_read_call"
            else item
            for item in request["input"]
        ]
        self.inputs[label] = (
            fingerprint(images),
            hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
        )

    def compare(self, label, baseline, groups, q, observed):
        parts = [predict(group, q) for group in groups]
        self.rows.append(
            dict(
                label=label,
                baseline=baseline,
                q=q,
                observed=observed,
                predictions={k: sum(p[k] for p in parts) for k in parts[0]},
            )
        )

    def report(self, base):
        if (
            base["verified_pairs"] != 223
            or base["unmatched_hashes"]
            or base["mismatches"]
            or len(self.rows) != 223
        ):
            raise ValueError("Replay verification failed")
        for r in self.rows:
            a, b = (self.inputs[r[k]] for k in ("label", "baseline"))
            r["sequence"] = a[0]
            r["same_pixels"] = a[0] == b[0]
            r["matched_except_compression"] = a == b

        def stats(rows):
            result = {}
            for key in rows[0]["predictions"]:
                bad = [r for r in rows if r["predictions"][key] != r["observed"]]
                result[key] = dict(
                    misses=len(bad),
                    distinct_missed_sequences=len({r["sequence"] for r in bad}),
                    absolute_error=sum(
                        abs(r["predictions"][key] - r["observed"]) for r in bad
                    ),
                )
            return dict(
                n=len(rows),
                distinct_sequences=len({r["sequence"] for r in rows}),
                rules=result,
            )

        return dict(
            archive=base["archive_sha256"],
            all=stats(self.rows),
            strict=stats([r for r in self.rows if r["matched_except_compression"]]),
            cases=self.rows,
        )


if __name__ == "__main__":
    observer = Comparison()
    print(json.dumps(observer.report(replay(sys.argv[1], observer)), indent=2))
