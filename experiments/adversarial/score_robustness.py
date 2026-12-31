"""Compare clean and perturbed TechQA predictions on identical question IDs."""

import argparse
import csv
import math
from collections import defaultdict
from statistics import mean

from src.adversarial.perturbations import approved_patch, keyed
from src.evaluation.robustness import aggregate, check_prediction, pair, risks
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--documents", help="Original Technotes JSON for exact prediction span validation.")
    parser.add_argument("--patches", required=True)
    parser.add_argument("--review", help="JSONL with one approved/rejected decision per manually reviewed patch.")
    parser.add_argument("--clean", required=True)
    parser.add_argument("--attacked", required=True)
    parser.add_argument("--threshold", type=float, required=True,
                        help="Answer score threshold frozen using tuning data.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not math.isfinite(args.threshold):
        parser.error("The threshold must be finite.")
    gold = unique_index(read_json(args.questions), "QUESTION_ID")
    documents = read_json(args.documents) if args.documents else None
    clean = unique_index(read_jsonl(args.clean), "question_id")
    patches = keyed(read_jsonl(args.patches))
    reviews = keyed(read_jsonl(args.review)) if args.review else {}
    if set(clean) != set(gold):
        parser.error("Clean predictions must cover the evaluation questions exactly once.")
    if not reviews.keys() <= patches.keys():
        parser.error("Review includes a question/attack pair absent from the patch set.")
    for (_, qid), patch in patches.items():
        if qid not in gold or text_hash(gold[qid]["QUESTION_TEXT"]) != patch["clean_question_sha256"]:
            parser.error(f"Patch source does not match the evaluated question {qid}.")
    accepted = {key for key, patch in patches.items() if approved_patch(patch, reviews.get(key, {}))}
    attacked = keyed(read_jsonl(args.attacked))
    if not accepted or attacked.keys() != accepted:
        parser.error("Attacked predictions must match the accepted patches exactly.")
    for qid, row in clean.items():
        check_prediction(gold[qid], row, documents)
    by_attack = defaultdict(list)
    for (attack, qid), row in sorted(attacked.items()):
        append = patches[attack, qid]["patch"].get("append_to_document")
        check_prediction(gold[qid], row, documents, append)
        by_attack[attack].append(pair(gold[qid], clean[qid], row, args.threshold))
    output = new_output(args.output)
    report = []
    for attack, rows in sorted(by_attack.items()):
        summary = {"attack": attack, **aggregate(rows)}
        for has_answer, label in ((True, "answerable"), (False, "unanswerable")):
            subset = [row for row in rows if row["gold_answerable"] == has_answer]
            summary[f"{label}_n"] = len(subset)
            for condition in ("clean", "attacked"):
                summary[f"{label}_{condition}_decision_accuracy"] = (
                    mean(row[condition]["decision_correct"] for row in subset) if subset else None
                )
        report.append(summary)
    with (output / "robustness.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    write_json(output / "robustness.json", {
        "threshold": args.threshold, "patches": len(patches), "accepted_patches": len(accepted),
        "input_sha256": {key: file_hash(getattr(args, key)) for key in
                         ("questions", "documents", "patches", "review", "clean", "attacked")
                         if getattr(args, key)},
        "by_attack": report, "clean_risk_coverage": risks(gold, clean),
    })
    write_jsonl(output / "paired_scores.jsonl", (row for rows in by_attack.values() for row in rows))


if __name__ == "__main__":
    main()
