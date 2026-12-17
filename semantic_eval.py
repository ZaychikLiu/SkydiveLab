"""A single cold model load followed by timed, single-goal CPU decisions."""

import json, argparse
from pathlib import Path
from time import perf_counter
from semantic import Encoder, Check, Index


def evaluate(folder, path, strict=False):
    start = perf_counter()
    encoder = Encoder(folder)
    bare = Index(encoder, rich=False)
    guard = Check(encoder)
    setup = 1000 * (perf_counter() - start)
    rows = []
    for i, case in enumerate(json.loads(path.read_text())):
        query = case["goal"]
        direct = bare.rank(query)[0]
        rich = guard.rank(query)[0]
        start = perf_counter()
        verdict = guard.inspect(query, strict=strict)
        ms = (perf_counter() - start) * 1000
        rows.append(dict(i=i, bare=direct, rich=rich, ms=ms, **verdict))
    return dict(setup_ms=setup, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--cases", type=Path, default=Path("semantic_holdout.json"))
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            evaluate(args.model, args.cases, args.strict), indent=2, allow_nan=False
        )
    )
