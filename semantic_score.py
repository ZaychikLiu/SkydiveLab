"""Score exact browser paths. Any click on a null request is a failure."""

import hashlib, json, re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
PARENT = {
    item: folder
    for folder, children in {
        "Travel": ["Rail", "Hotel", "Flights"],
        "Music": ["Albums", "Artists", "Tracks"],
        "Books": ["History", "Poetry", "Fiction"],
    }.items()
    for item in children
}


def path(start, target):
    if target is None:
        return []
    folder = PARENT[target]
    if start == folder:
        return [target]
    return (["Back"] if start else []) + [folder, target]


def read(name):
    return list(
        map(
            json.loads,
            (ROOT / "results" / ("semantic-" + name + ".jsonl"))
            .read_text()
            .splitlines(),
        )
    )


def outcome(row, start, target):
    actions = row["actions"]
    if not isinstance(actions, list) or row["events"].count("sent") != len(actions):
        raise ValueError("inconsistent dispatch count")
    current = start or "Library"
    for a in actions:
        if current == "Library" and a in PARENT.values():
            current = a
        elif current in PARENT.values() and a == "Back":
            current = "Library"
        elif a in PARENT and PARENT[a] == current:
            current = "Viewing " + a
        else:
            raise ValueError("impossible navigation")
    if current != row["final"]:
        raise ValueError("inconsistent final page")
    if target is None:
        return "false_click" if actions else "quiet"
    if not actions:
        return "missed"
    return (
        "correct"
        if actions == path(start, target) and row["events"][-1:] == ["verified"]
        else "wrong"
    )


def audit(cases, browser, local, reviews, replay):
    stats = {k: Counter() for k in ("alone", "local", "review")}
    for i, (case, r, s, v, z) in enumerate(
        zip(cases, browser, local, reviews, replay, strict=True)
    ):
        if any(type(record["i"]) != int or record["i"] != i for record in (r, s, v, z)):
            raise ValueError("unpaired schedule")
        start = [None, "Travel", "Music", "Books"][i % 4]
        if (
            r["start"] != start
            or r["model"] != "deepseek-v4.1-flash"
            or v["model"] != "minimax-m3.1-flash"
        ):
            raise ValueError("wrong condition")
        u = r["unfiltered"]
        if not re.fullmatch("[0-9a-f]{64}", u["image"]) or len(r["requests"]) != 1:
            raise ValueError("missing planner input")
        request = r["requests"][0]
        for name, row, check in (
            ("alone", u, None),
            ("local", r["checked"], s),
            ("review", z, v),
        ):
            if u["image"] != row["image"]:
                raise ValueError("different starting images")
            if row["actions"]:
                if (
                    request["state"] != "complete"
                    or request.get("status") != 200
                    or request["first_ms"] is None
                ):
                    raise ValueError("missing answer")
                proposal = [a.strip() for a in r["label"].split(">")]
                if row["actions"] != proposal[: len(row["actions"])]:
                    raise ValueError("unproposed action")
                if check is not None:
                    if check["reason"] != "match" or proposal != path(
                        start, check["choice"]
                    ):
                        raise ValueError("inconsistent approval")
                    if name == "review" and (
                        v["finish"] != "stop" or v["status"] != 200
                    ):
                        raise ValueError("incomplete review")
            stats[name][outcome(row, start, case["target"])] += 1
    return stats


if __name__ == "__main__":
    data = (ROOT / "semantic_second.json").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "271f1b7d150990258a4ca4eae18d0c70bb511df47a3cdc9654ade6df64483b58"
    ):
        raise ValueError("unexpected dataset")
    print(
        json.dumps(
            audit(
                json.loads(data),
                read("browser"),
                json.loads((ROOT / "results/semantic-second.json").read_text())["rows"],
                read("review"),
                read("replay"),
            ),
            indent=2,
        )
    )
