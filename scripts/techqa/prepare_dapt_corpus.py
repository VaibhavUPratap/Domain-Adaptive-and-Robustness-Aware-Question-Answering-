"""Select a reproducible, deduplicated DAPT sample from the TechQA release."""

import argparse
from pathlib import Path

from src.domain_adaptation.corpus import get_exclusions, sample
from src.utils.experiment_io import file_hash, new_output, write_json, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--techqa", type=Path, required=True)
    parser.add_argument("--exclude-questions", type=Path, nargs="*", default=[],
                        help="Additional held-out question files, including the final tuning split.")
    parser.add_argument("--exclude-documents", type=Path, nargs="*", default=[])
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--held-out", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--reference-tokenizer", required=True)
    parser.add_argument("--reference-revision")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not 0 < args.held_out < args.count:
        parser.error("Require 0 < --held-out < --count.")
    root = args.techqa
    question_files = [root / "training_and_dev/dev_Q_A.json",
                      root / "validation/validation_questions.json", *args.exclude_questions]
    doc_files = [root / "training_and_dev/training_dev_technotes.json",
                 root / "validation/validation_technotes.json", *args.exclude_documents]
    corpus = root / "technote_corpus/full_technote_collection.txt.bz2"
    blocked_ids, blocked_text = get_exclusions(question_files, doc_files)
    selected, counts = sample(corpus, args.count, args.seed, blocked_ids, blocked_text)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.reference_tokenizer, revision=args.reference_revision)
    output = new_output(args.output)
    manifest = []
    for split, rows in (("validation", selected[:args.held_out]), ("train", selected[args.held_out:])):
        write_jsonl(output / f"{split}.jsonl", rows)
        for row in rows:
            tokens = tokenizer.encode(row["text"], add_special_tokens=False, verbose=False)
            manifest.append({"document_id": row["document_id"], "text_sha256": row["text_sha256"],
                             "split": split, "reference_tokens": len(tokens)})
    write_jsonl(output / "documents.jsonl", manifest)
    write_json(output / "corpus.json", {
        "seed": args.seed, "algorithm": "Lowest seeded hashes of unique normalized text",
        "source_sha256": file_hash(corpus),
        "excluded_questions": {str(path): file_hash(path) for path in question_files},
        "excluded_document_ids": len(blocked_ids), "excluded_text_hashes": len(blocked_text),
        "reference_tokenizer": args.reference_tokenizer, "reference_revision": args.reference_revision,
        "scan": counts,
        "statistics": {split: {
            "documents": sum(row["split"] == split for row in manifest),
            "reference_tokens": sum(row["reference_tokens"] for row in manifest if row["split"] == split),
            "file_sha256": file_hash(output / f"{split}.jsonl"),
        } for split in ("train", "validation")},
    })


if __name__ == "__main__":
    main()
