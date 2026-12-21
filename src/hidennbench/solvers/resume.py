"""Validate case identity and output bytes before reusing any result."""

import hashlib
import json


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rd(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_resume(folder, expected):
    if not folder.exists():
        return False
    if not (folder / "result.json").exists() or not (folder / "run.json").exists():
        raise RuntimeError("incomplete prior evaluation")
    if rd(folder / "run.json")["config"] != expected:
        raise RuntimeError("solver, source, time step or input changed")
    if sha(folder / "u.npz") != rd(folder / "result.json")["output_sha"]:
        raise RuntimeError("result hash mismatch")
    return True
