"""Content identity shared by serving, benchmarking and the offline registry."""

import hashlib
import json
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1] / "artifacts"
FILES = (
    "gru_v1.zip",
    "gru_v1.npz",
    "ranges_v1.json.gz",
    "ranges_v2.json.gz",
    "ranges_play_v2.json.gz",
    "response_v1.json.gz",
    "sizing_v1.json.gz",
)


def manifest(directory=DIRECTORY):
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in FILES}


def bundle_id(directory=DIRECTORY):
    return hashlib.sha256(json.dumps(manifest(directory), sort_keys=True).encode()).hexdigest()
