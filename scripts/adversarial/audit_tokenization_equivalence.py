"""Identify perturbations that produce the same QA windows as the clean input."""

import argparse
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from src.evaluation.techqa_reader import labeled_request, same_reader_inputs, validate_settings
from src.utils.experiment_io import file_hash, read_json, read_jsonl, unique_index, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--documents", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    settings = read_json(args.settings)["qa"]
    questions = Path(settings["evaluation_questions"])
    clean = unique_index(read_json(questions), "QUESTION_ID")
    docs = read_json(args.documents)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    validate_settings(tokenizer, settings)
    equivalent = []
    counts = Counter()
    for row in read_jsonl(args.inputs):
        qid, attack = row["question_id"], row["attack"]
        if same_reader_inputs(tokenizer, labeled_request(clean[qid]), row, docs, settings):
            equivalent.append({"question_id": qid, "attack": attack})
            counts[attack] += 1
    write_json(args.output, {
        "definition": "Ordered input tensors, CLS positions, and character offsets are identical across all candidate windows.",
        "source_sha256": {
            "tokenizer": file_hash(args.checkpoint / "tokenizer.json"), "questions": file_hash(questions),
            "settings": file_hash(args.settings), "documents": file_hash(args.documents),
            "inputs": file_hash(args.inputs),
        },
        "equivalent_counts": dict(counts), "identical_windows": equivalent,
    })
    print(f"{len(equivalent)} variants have identical reader windows. {dict(counts)}")


if __name__ == "__main__":
    main()
