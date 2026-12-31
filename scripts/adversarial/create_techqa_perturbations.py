"""Build TechQA perturbation patches while retaining the original evaluation inputs."""

import argparse
from collections import Counter

from src.adversarial.perturbations import ATTACKS, build_patches
from src.utils.experiment_io import (
    file_hash,
    new_output,
    read_json,
    text_hash,
    unique_index,
    write_json,
    write_jsonl,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--aliases", help="Reviewed JSON map from product name to an equivalent alias.")
    parser.add_argument("--paraphrases", help="JSON map from evaluation question ID to proposed paraphrase.")
    parser.add_argument("--extended-error-codes", action="store_true",
                        help="Propose near misses for IBM-style diagnostic codes found in question bodies.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = unique_index(read_json(args.questions), "QUESTION_ID")
    docs = read_json(args.documents)
    aliases = read_json(args.aliases) if args.aliases else {}
    paraphrases = read_json(args.paraphrases) if args.paraphrases else {}
    if not set(paraphrases) <= rows.keys():
        parser.error("Paraphrase IDs must belong to the evaluation questions.")
    missing_candidates = {doc_id for row in rows.values() for doc_id in row["DOC_IDS"]} - docs.keys()
    if missing_candidates:
        parser.error(f"{len(missing_candidates)} candidate documents are missing.")
    patches = []
    bad_spans = []
    for qid, row in sorted(rows.items()):
        if row["ANSWERABLE"] == "Y":
            if row["DOCUMENT"] not in row["DOC_IDS"]:
                parser.error(f"The reference document is not a candidate for {qid}.")
            text = docs[row["DOCUMENT"]]["text"]
            start, end = int(row["START_OFFSET"]), int(row["END_OFFSET"])
            if text[start:end] != row["ANSWER"]:
                bad_spans.append(qid)
                continue
        for attack, patch, review in build_patches(
            row, docs, aliases, paraphrases, extended_error_codes=args.extended_error_codes
        ):
            patches.append({
                "question_id": qid, "attack": attack, "patch": patch,
                "clean_question_sha256": text_hash(row["QUESTION_TEXT"]),
                "review_status": "pending" if review else "automatic_whitespace_check",
            })
    output = new_output(args.output)
    write_jsonl(output / "patches.jsonl", patches)
    counts = Counter(row["attack"] for row in patches)
    write_json(output / "validation.json", {
        "question_count": len(rows), "invalid_source_span_ids": bad_spans,
        "generated_by_attack": {kind: counts[kind] for kind in ATTACKS},
        "manual_review_required": sum(row["review_status"] == "pending" for row in patches),
        "questions_sha256": file_hash(args.questions), "documents_sha256": file_hash(args.documents),
        "aliases_sha256": file_hash(args.aliases) if args.aliases else None,
        "paraphrases_sha256": file_hash(args.paraphrases) if args.paraphrases else None,
    })
    write_jsonl(output / "review_template.jsonl", (
        {"question_id": row["question_id"], "attack": row["attack"], "approved": None, "notes": ""}
        for row in patches if row["review_status"] == "pending"
    ))


if __name__ == "__main__":
    main()
