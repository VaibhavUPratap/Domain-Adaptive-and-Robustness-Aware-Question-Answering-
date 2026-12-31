"""Durable checkpoint and journal helpers for the resumable QA runners."""

import json
import os
from pathlib import Path


class PauseRun(SystemExit):
    def __init__(self):
        super().__init__(75)


def pause_requested():
    flag = os.environ.get("TECHQA_STOP_FILE")
    return bool(flag and Path(flag).exists())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def resume_jsonl(path, expected, key):
    """Return a verified prefix, dropping only an unfinished final write."""
    if not path.exists():
        return []
    rows = []
    with path.open("r+b") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                stream.truncate(start)
                break
            row = json.loads(line)
            if len(rows) >= len(expected) or key(row) != expected[len(rows)]:
                raise ValueError(f"Saved predictions do not match the expected order in {path}.")
            rows.append(row)
    return rows


def append_prediction(stream, row, *, durable):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    if durable:
        os.fsync(stream.fileno())


def save_training_state(path, state):
    import torch

    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
