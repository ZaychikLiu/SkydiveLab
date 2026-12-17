"""Audit the paired local OCR-only runs and separate abstentions from terminal errors."""

import json
from pathlib import Path
import sys

if __package__:
    from .read_score import check
else:
    from read_score import check


def compare(root):
    hashes = {}
    result = {}
    for variant, n in [("prior", 36), ("strict", 60), ("bounded", 60)]:
        with (root / f"mini-{variant}.jsonl").open() as f:
            rows = list(map(json.loads, f))
        check(rows, 224, n, visible=True, policies=("first", "ocr"))
        for row in rows:
            key = row["task"], row["seed"], row["policy"]
            first = row["steps"][0]
            frame = (first["sha"], first["boxes"], row["browser"])
            if hashes.setdefault(key, frame) != frame:
                raise ValueError("unpaired initial observation")
        for start, stop in [(224, 260), (260, 284)]:
            if start >= 224 + n:
                continue
            part = [
                r for r in rows if start <= r["seed"] < stop and r["policy"] == "ocr"
            ]
            result[variant + str(start)] = dict(
                n=len(part),
                success=sum(r["success"] for r in part),
                negative=sum(r["raw"] == -1 for r in part),
                unfinished=sum(not r["done"] for r in part),
                unfinished_after_click=sum(
                    not r["done"] and any(s["action"] is not None for s in r["steps"])
                    for r in part
                ),
                conflict_actions=[
                    r["steps"][0]["action"]
                    for r in part
                    if r["seed"] == 236
                    and r["task"] in ("click-test-2", "click-button-sequence")
                ],
            )
    return result


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
