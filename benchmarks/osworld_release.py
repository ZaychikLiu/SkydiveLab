"""OSWorld 2.1 preflight. Never import, execute or print task contents."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.request import urlopen

TAG = "osworld-v2.1"
BASE = (
    "https://raw.githubusercontent.com/xlang-ai/OSWorld-V2/"
    + TAG
    + "/benchmark_releases/"
)
PIN = "978686683bdf9f946703c1d316cbbd29c0e3ea97396e48d940ee92c597806ecf"


def require(test, label):
    if not test:
        raise ValueError(label)


def verified(blob, pin):
    require(hashlib.sha256(blob).hexdigest() == pin, "release digest mismatch")
    return json.loads(blob)


def fetch(suffix):
    with urlopen(BASE + TAG + suffix, timeout=20) as response:
        return response.read(1 << 20)


def index(release, blob):
    manifest = release["task_hash_manifest"]
    tasks = release["tasks"]
    table = verified(blob, manifest["sha256"].removeprefix("sha256:"))
    require(
        release["release"] == TAG
        and table["source_revision"] == tasks["commit"] == manifest["source_revision"],
        "wrong release",
    )
    require(
        table["repository"] == tasks["repository"]
        and len(table["files"]) == table["task_count"] == manifest["task_count"] == 108,
        "wrong task set",
    )
    for name, item in table["files"].items():
        require(
            re.fullmatch(r"task_[0-9]+\.py", name)
            and re.fullmatch("[0-9a-f]{64}", item["sha256"])
            and item["size"] > 0,
            "invalid index",
        )
    return table["files"]


def check_files(root, files):
    require(
        root.is_dir() and {p.name for p in root.glob("task_*.py")} == set(files),
        "missing or unexpected task",
    )
    for name, spec in files.items():
        path = root / name
        require(
            not path.is_symlink()
            and path.is_file()
            and path.stat().st_size == spec["size"],
            "file type or size",
        )
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"],
            "task digest mismatch",
        )
    return len(files)


def preflight(api, root=None):
    release = verified(fetch(".json"), PIN)
    files = index(release, fetch(".task_hashes.json"))
    image = release["provider_images"]["docker"]["ubuntu"]
    repos = [
        (release[k]["repository"], release[k]["commit"])
        for k in ("tasks", "assets", "public_assets")
    ]
    repos.append((image["artifact_repository"], image["artifact_revision"]))
    checks = []
    for name, commit in repos:
        meta = api.dataset_info(name, revision=TAG)
        require(meta.sha == commit, "dataset revision mismatch")
        access = True
        try:
            api.auth_check(name, repo_type="dataset")
        except Exception as e:
            if getattr(getattr(e, "response", None), "status_code", None) not in (
                401,
                403,
            ):
                raise
            access = False
        checks.append(
            dict(
                dataset=name, revision=commit, gated=bool(meta.gated), accessible=access
            )
        )
    return dict(
        release=TAG,
        manifest_tasks=len(files),
        local_verified=check_files(root, files) if root else None,
        datasets=checks,
        vm_bytes=image["artifact_size"],
        evaluated=False,
    )


if __name__ == "__main__":
    from huggingface_hub import HfApi

    p = argparse.ArgumentParser()
    p.add_argument("--tasks", type=Path)
    result = preflight(HfApi(), p.parse_args().tasks)
    print(json.dumps(result, indent=2))
    sys.exit(0 if all(x["accessible"] for x in result["datasets"]) else 2)
