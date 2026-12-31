"""Recreate the local QA split files from the archived public-release question IDs."""

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path

from src.utils.experiment_io import file_hash, read_json, unique_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--training-source", type=Path, required=True)
    parser.add_argument("--tuning-output", type=Path, required=True)
    parser.add_argument("--splits-output", type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive
    provenance = read_json(archive / "provenance.json")
    if file_hash(args.training_source) != provenance["train_release_sha256"]:
        parser.error("Training release does not match the archived split.")
    if file_hash(archive / "splits.json") != provenance["splits_sha256"]:
        parser.error("The archived split manifest has changed.")
    clean = unique_index(read_json(args.training_source), "QUESTION_ID")
    ids = read_json(archive / "tuning_ids.json")
    if len(set(ids)) != len(ids) or not set(ids) <= clean.keys():
        parser.error("Tuning IDs must be unique and occur in the training release.")
    tuning = [clean[qid] for qid in ids]
    encoded = (json.dumps(tuning, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if sha256(encoded).hexdigest() != provenance["tuning_questions_sha256"]:
        parser.error("The reconstructed tuning questions do not match the archived checksum.")
    outputs = [(args.tuning_output, provenance["tuning_questions_sha256"]),
               (args.splits_output, provenance["splits_sha256"])]
    for path, expected in outputs:
        if path.exists() and file_hash(path) != expected:
            parser.error(f"Existing file differs from the archive: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    if not args.tuning_output.exists():
        with args.tuning_output.open("xb") as stream:
            stream.write(encoded)
    if not args.splits_output.exists():
        with (archive / "splits.json").open("rb") as source, args.splits_output.open("xb") as target:
            shutil.copyfileobj(source, target)
    print(f"Verified {len(tuning)} tuning questions and restored the split manifest.")


if __name__ == "__main__":
    main()
