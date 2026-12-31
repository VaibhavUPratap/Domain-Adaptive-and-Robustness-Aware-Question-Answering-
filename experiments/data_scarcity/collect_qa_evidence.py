"""Summarize a completed TechQA reader evaluation and its paired robustness report."""

import argparse
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from src.evaluation.robustness import answered, score
from src.utils.experiment_io import file_hash, read_json, read_jsonl, unique_index, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--release-evaluation", type=Path, required=True)
    parser.add_argument("--robustness", type=Path, required=True)
    parser.add_argument("--prediction-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    metrics = read_json(root / "metrics.json")
    release = read_json(args.release_evaluation)
    robustness = read_json(args.robustness)
    inference = read_json(args.prediction_run)
    predictions = unique_index(read_jsonl(root / "predictions.jsonl"), "question_id")
    gold = unique_index(read_json(args.questions), "QUESTION_ID")
    threshold = metrics["threshold"]
    if (not gold or gold.keys() != predictions.keys()
            or not threshold == release["fixed_threshold"] == robustness["threshold"]):
        parser.error("The prediction set or fixed threshold disagrees across evaluation artifacts.")
    questions_hash = file_hash(args.questions)
    predictions_hash = file_hash(root / "predictions.jsonl")
    if (questions_hash != metrics["source_sha256"]["evaluation_questions"]
            or questions_hash != release["input_sha256"]["questions"]
            or predictions_hash != release["input_sha256"]["predictions"]
            or predictions_hash != robustness["input_sha256"]["clean"]
            or file_hash(args.prediction_run.parent / "predictions.jsonl") != robustness["input_sha256"]["attacked"]):
        parser.error("The evaluation questions or clean predictions have changed.")
    partitions = {}
    decisions = Counter()
    for qid, row in gold.items():
        group = "answerable" if row["ANSWERABLE"] == "Y" else "unanswerable"
        partitions.setdefault(group, []).append(score(row, predictions[qid], threshold))
        decisions[group] += answered(predictions[qid], threshold)
    groups = {group: {
        "questions": len(records), "predicted_answerable": decisions[group],
        "character_f1": mean(row["character_f1"] for row in records),
        "answerability_accuracy": mean(row["decision_correct"] for row in records),
    } for group, records in partitions.items()}
    file_f1 = release["character_f1_percent"] / 100
    if not math.isclose(file_f1, metrics["evaluation"]["character_f1"], abs_tol=1e-10):
        parser.error("The official TechQA evaluator disagrees with the reader's character F1.")
    count = len(gold)
    write_json(args.output, {
        "stage": metrics["stage"], "labelled_training_questions": metrics["training_question_count"],
        "supervised_training_questions": metrics["supervised_question_count"],
        "evaluation_questions": count, "fixed_threshold": threshold, "character_f1": file_f1,
        "always_abstain_character_f1": len(partitions.get("unanswerable", [])) / count,
        "by_answerability": groups,
        "accepted_perturbations": robustness["accepted_patches"],
        "perturbations_with_identical_reader_windows": inference.get("exact_clean_window_reuses", 0),
        "robustness": [{key: row[key] for key in ("attack", "n", "clean_character_f1",
                         "attacked_character_f1", "drop_character_f1", "prediction_flip_rate")}
                       for row in robustness["by_attack"]],
    })


if __name__ == "__main__":
    main()
