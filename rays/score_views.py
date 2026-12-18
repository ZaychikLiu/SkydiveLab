"""Check paired camera records without invoking JAX."""

import json, math, re
from pathlib import Path
from statistics import median

PIN = "97b2cd53f7706a6436fd3a4ff3b5f43b7ce37b4a8636c8f3a01560117f9fb207"


def require(condition):
    if not condition:
        raise ValueError("inconsistent camera trial")


PROJECTED = "3d0356687b09757f7230a807cd3d94dfeaf46b5ba8592f4d2b07a2d99b75748b"
SCALED = "80bd89e9bc37b4cae72caa50529785740d3f25224fe29c0ed966667f0dcdd3a6"
COMBINED = "9656ab76cf384e37afe2e7dd42105479f347eec46c411a41615196b5be8059e6"
SLOPES = "29cfc115689976f6419820c27ac00278fd9668b8e1d88eb06ad77e4f47d9a959"
FOCUS = (
    "15574bf7a0f040348ec38e6a11ea8a19104ff631c364a9db3d0177bc1f7ef3c5",
    "b7c709b6da92575ed62adc00c4f2333db6e59730d7ec5c8d45a0e547fdab3392",
)
ALT = (
    "de07e7197fd51f64002b6b9624779eb2f883819e4a7f422b927f06bd4338b88d",
    "157ad225248bf4a0d4bdda6d5001f0a0d7e0e6b8efc32edfd11a534052e733db",
)
RUNS = {
    "focus8k": (True, SLOPES, False, FOCUS),
    "focusalt": (True, SLOPES, True, ALT),
    "mix4k": (False, COMBINED, False),
    "mix8k": (True, COMBINED, False),
    "slope8k": (True, SLOPES, False),
    "pinpair": (False, PIN, False),
    "edgepair": (False, PROJECTED, False),
    "tilepair": (False, PROJECTED, False),
    "pin8k": (True, PIN, False),
    "rel8k": (True, SCALED, False),
    "test8k": (True, SCALED, True),
}


def audit(rows, large, pin=PIN, fresh=False, cameras=None):
    if cameras is not None:
        require(tuple(r.get("camera_sha256") for r in rows) == cameras)
    order = ["view", "near", "near_validation", "view_validation"]
    require([r["trial"] for r in rows] == (order[2:] if large else order))
    size = 2 if large else 1
    pixels = size * size * 3840 * 2160
    table = {}
    for report in rows:
        name = report["trial"]
        (stage,) = report["stages"]
        require(
            stage["adapter_sha256"] == pin
            and stage["devices_used"] == 4
            and stage["device_kind"].startswith("TPU")
        )
        require(
            (
                stage["width"],
                stage["height"],
                stage["grid"],
                stage["layers"],
                stage["triangles"],
                stage["pixels"],
            )
            == (3840 * size, 2160 * size, 2048 * size, 1, 8388608 * size * size, pixels)
        )
        require(stage["mode"] == "bvh" and stage["status"] in ("failed", "passed"))
        views = stage["conditions"]
        require(
            set(views)
            == (
                ({"south", "north", "rim"} if fresh else {"high", "low", "edge"})
                if name.endswith("validation")
                else {"left", "right", "steep"}
            )
        )
        passed = True
        for key, detail in views.items():
            samples = detail["timed_s"]
            require(
                len(samples) == 3
                and all(
                    type(t) in (float, int) and t > 0 and math.isfinite(t)
                    for t in samples
                )
            )
            require(
                median(samples) == detail["median_s"] and detail["repeat_ok"] is True
            )
            require(re.fullmatch("[0-9a-f]{64}", detail["sha256"]))
            o = detail["oracle"]
            require(
                o["tested"] == pixels and o["allowed_failed_pixels"] == pixels // 10000
            )
            require(0 < o["multiple"] <= o["hits"] < pixels and o["max_layers"] >= 2)
            counts = [
                o[k]
                for k in (
                    "missed",
                    "spurious",
                    "material_errors",
                    "occlusion_errors",
                    "depth_errors",
                )
            ]
            n = o["failed_pixels"]
            require(all(type(v) == int and 0 <= v <= pixels for v in counts + [n]))
            require(
                max(counts) <= n <= sum(counts) and o["missed"] + o["spurious"] <= n
            )
            require(
                o["emitted"]["checked"] == min(n, 16384)
                and 0 <= o["emitted"]["still_wrong"] <= o["emitted"]["checked"]
            )
            require(
                0 <= o["direction_max_error"] < 1e-6
                and (n <= pixels // 10000) == o["ok"]
            )
            passed &= o["ok"]
            table[name, key] = detail
        require(report["ok"] == passed == (stage["status"] == "passed"))
    require(
        len(
            {
                (
                    r["stages"][0]["device_kind"],
                    r["stages"][0]["jax"],
                    r["stages"][0]["numpy"],
                )
                for r in rows
            }
        )
        == 1
    )
    comparison = {}
    for name, key in table:
        if not name.startswith("view"):
            continue
        a, b = table[name, key], table[name.replace("view", "near"), key]
        for field in ("hits", "multiple", "max_layers"):
            require(a["oracle"][field] == b["oracle"][field])
        comparison[key] = [
            dict(
                errors=v["oracle"]["failed_pixels"],
                miss=v["oracle"]["missed"],
                extra=v["oracle"]["spurious"],
                depth=v["oracle"]["depth_errors"],
                material=v["oracle"]["material_errors"],
                shadow=v["oracle"]["occlusion_errors"],
                residual=v["oracle"]["emitted"]["still_wrong"],
                ms=round(v["median_s"] * 1000, 2),
            )
            for v in (a, b)
        ]
    return comparison


if __name__ == "__main__":
    folder = Path(__file__).parent
    for name, config in RUNS.items():
        print(
            name,
            json.dumps(
                audit(json.loads((folder / (name + ".json")).read_text()), *config)
            ),
        )
