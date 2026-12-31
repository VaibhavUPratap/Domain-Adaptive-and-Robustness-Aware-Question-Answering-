"""Export label-free clean and approved attacked TechQA requests for the shared QA runner."""

import argparse
from collections import defaultdict

from src.utils.experiment_io import (
    file_hash,
    new_output,
    read_json,
    read_jsonl,
    text_hash,
    unique_index,
    write_json,
    write_jsonl,
)
from src.adversarial.perturbations import approved_patch, keyed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--patches", required=True)
    parser.add_argument("--review")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    gold = unique_index(read_json(args.questions), "QUESTION_ID")
    patches = keyed(read_jsonl(args.patches))
    reviews = keyed(read_jsonl(args.review)) if args.review else {}
    if not reviews.keys() <= patches.keys():
        parser.error("Review contains unknown variants.")
    clean = {qid: {
        "question_id": qid, "question_title": row["QUESTION_TITLE"],
        "question_text": row["QUESTION_TEXT"], "candidate_doc_ids": row["DOC_IDS"],
    } for qid, row in sorted(gold.items())}
    attacked = defaultdict(list)
    for (attack, qid), variant in sorted(patches.items()):
        if not approved_patch(variant, reviews.get((attack, qid), {})):
            continue
        row = clean[qid]
        if text_hash(row["question_text"]) != variant["clean_question_sha256"]:
            raise ValueError(f"Source question changed for {qid}.")
        patch = variant["patch"]
        append = patch.get("append_to_document")
        updated = dict(row, attack=attack, question_text=patch.get("question_text", row["question_text"]))
        if append:
            if append["document_id"] not in row["candidate_doc_ids"]:
                raise ValueError(f"Invalid candidate document override for {qid}.")
            # The shared runner applies overrides by candidate ID, without seeing gold labels.
            updated["append_to_document"] = append
        attacked[attack].append(updated)
    output = new_output(args.output)
    write_jsonl(output / "clean.jsonl", clean.values())
    write_jsonl(output / "attacked.jsonl", (row for rows in attacked.values() for row in rows))
    write_json(output / "inputs.json", {
        "questions_sha256": file_hash(args.questions), "patches_sha256": file_hash(args.patches),
        "review_sha256": file_hash(args.review) if args.review else None,
        "clean_count": len(clean), "attack_counts": {key: len(rows) for key, rows in attacked.items()},
    })


if __name__ == "__main__":
    main()
