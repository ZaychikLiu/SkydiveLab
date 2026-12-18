"""Replay all matched Astra cases in a fresh process.

    python3 -B extended.py path/to/downloads/astra-reproduce.zip

Executes the pinned upstream fixture generators offline in a temporary
directory. Only label/baseline links come from the published checks table.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

PIN = "07b62c91017a3deaf28b7f44339694b7e796f764f66f3889fce6e6a4f2e3df57"


def measure(savings, assets, observer=None):
    import bounds, controls2, count, followup, replicate_controls
    import robustness, study, vision

    # PNG encoders can emit different byte streams for identical pixels.
    # Restore the original bytes only on exact pixel and dimension matches.
    from PIL import Image

    png = {}
    for path in sorted(assets.glob("*.png")):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest()[:14] != path.stem:
            raise ValueError(path.name)
        with Image.open(path) as image:
            png[image.size, hashlib.sha256(image.convert("RGB").tobytes()).digest()] = (
                data
            )

    original = study.probe.png

    def encode(frame):
        key = (frame.shape[1], frame.shape[0]), hashlib.sha256(frame.tobytes()).digest()
        return study.probe.url(png[key]) if key in png else original(frame)

    study.probe.png = encode
    with open("data/checks.csv", encoding="utf-8-sig") as f:
        controls = {r["label"]: r["baseline"] for r in csv.DictReader(f)}
    with open("data/responses.jsonl", encoding="utf-8") as f:
        records = {r["label"]: r for r in map(json.loads, f) if r.get("status") == 200}

    generators = (
        study.verify20,
        count.formula,
        count.scaling,
        count.blocks,
        bounds.edgecases,
        bounds.streamcases,
        vision.marks,
        vision.extra,
        robustness.compare,
        robustness.repeat_corners,
        controls2.extended,
        replicate_controls.testjobs,
        followup.decisive,
        followup.zoom,
    )
    cases = []
    verified = set()
    unmatched = []
    for generate in generators:
        for job in generate():
            label, mode, images, params = job
            row = records[label]
            request = study.req(job)
            digest = study.bodyhash(request)
            if digest != row.get("normalized_sha256", row["request_sha256"]):
                # PNG bytes can depend on the Pillow and zlib versions.
                # Keep the numerical comparison and flag unverified inputs.
                unmatched.append(label)
            else:
                verified.add(label)
            if (
                row["n"] != len(images)
                or row["shape"] != list(images[0].shape[:2])
                or row["params"]["compression"] != params["compression"]
                or row["prompt"] != params["prompt"]
            ):
                raise ValueError(f"Input metadata mismatch: {label}")
            q = params["compression"]
            if observer:
                observer.record(label, request, images)
            if not q:
                continue
            control = records[controls[label]]
            if control["params"]["compression"] != 0 or any(
                control[k] != row[k] for k in ("n", "shape", "prompt", "model")
            ):
                raise ValueError(f"Invalid control: {label}")
            observed = control["usage"]["input_tokens"] - row["usage"]["input_tokens"]
            # Adjacent video calls can pair unless a dialogue turn intervenes.
            groups = [images]
            if label.startswith("split_") and "_chat_" in label:
                cut = int(label.split("_")[2])
                groups = [images[:cut], images[cut:]]
            predicted = sum(savings(segment, q) for segment in groups)
            if observer:
                observer.compare(label, controls[label], groups, q, observed)
            cases.append(
                dict(
                    label=label,
                    baseline=controls[label],
                    q=q,
                    observed=observed,
                    predicted=predicted,
                )
            )
    if (
        len(cases) != 223
        or {c["label"] for c in cases} != controls.keys()
        or not set(controls.values()) <= verified.union(unmatched)
    ):
        raise ValueError("Incomplete coverage")
    import PIL

    return dict(
        archive_sha256=PIN,
        pillow=PIL.__version__,
        verified_video_requests=len(verified),
        unmatched_hashes=unmatched,
        verified_pairs=sum(
            c["label"] in verified and c["baseline"] in verified for c in cases
        ),
        checked=len(cases),
        mismatches=sum(c["observed"] != c["predicted"] for c in cases),
        cases=cases,
    )


def offline_only(event, args):
    if event.startswith(("socket.", "subprocess.")) or event == "os.system":
        raise PermissionError(event)


def replay(archive, observer=None):
    from probe import savings

    # Upstream uses a module with the same name. Isolate it to this CLI.
    del sys.modules["probe"]
    sys.addaudithook(offline_only)
    assets = Path(archive).resolve().parents[1] / "assets" / "frames"
    before = Path.cwd()
    with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(archive) as z:
        if hashlib.sha256(Path(archive).read_bytes()).hexdigest() != PIN:
            raise ValueError("Only the reviewed archive is supported")
        root = "astra-reproduce/retest/"
        z.extractall(folder, [name for name in z.namelist() if name.startswith(root)])
        os.chdir(Path(folder) / root)
        sys.path.insert(0, str(Path.cwd()))
        try:
            result = measure(savings, assets, observer)
        finally:
            os.chdir(before)
        return result


if __name__ == "__main__":
    result = replay(sys.argv[1])
    print(json.dumps(result, indent=2))
    sys.exit(int(result["mismatches"] > 0))
