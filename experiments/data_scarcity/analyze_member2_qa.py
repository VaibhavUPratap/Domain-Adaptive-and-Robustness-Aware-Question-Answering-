"""Recompute the answerability and paired analyses for verified Member 2 QA runs."""

import argparse
import csv
import itertools
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.adversarial.perturbations import keyed
from src.evaluation.paired_analysis import interval
from src.evaluation.robustness import answered, score
from src.utils.experiment_io import file_hash, new_output, read_json, read_jsonl, unique_index, write_json


def paired_effect(rows, rng):
    """Resample seeds and questions separately to preserve their pairing."""
    question_ids = next(iter(rows.values())).keys()
    if not question_ids or any(values.keys() != question_ids for values in rows.values()):
        raise ValueError("Paired comparisons require matching question IDs across seeds.")
    by_seed = {seed: mean(values.values()) for seed, values in sorted(rows.items())}
    by_question = [mean(values[qid] for values in rows.values()) for qid in sorted(question_ids)]
    deltas = list(by_seed.values())
    observed = mean(deltas)
    signs = itertools.product((-1, 1), repeat=len(deltas))
    p_value = mean(abs(mean(sign * delta for sign, delta in zip(choice, deltas, strict=True)))
                   >= abs(observed) - 1e-12 for choice in signs)
    return {"questions": len(question_ids), "mean": observed, "by_seed": by_seed,
            "seed_bootstrap_95_ci": interval(deltas, 10000, rng),
            "question_bootstrap_95_ci_at_observed_seeds": interval(by_question, 10000, rng),
            "paired_seed_sign_flip_p_unadjusted": p_value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--verified-summary", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = read_json(args.protocol)
    summary = read_json(args.verified_summary)
    if (not protocol.get("team_approved") or summary["protocol_sha256"] != file_hash(args.protocol)
            or summary["complete"] != summary["assigned"] or summary["complete"] != 15):
        parser.error("The approved protocol and a complete verified 15-run summary are required.")
    questions = protocol["qa"]["evaluation_questions"]
    if file_hash(questions) != protocol["qa_input_sha256"]["evaluation_questions"]:
        parser.error("The evaluation set disagrees with the approved protocol.")
    gold = unique_index(read_json(questions), "QUESTION_ID")
    attacked_inputs = protocol["robustness"]["attacked_inputs"]
    if file_hash(attacked_inputs) != protocol["robustness"]["sha256"]["attacked_inputs"]:
        parser.error("The perturbation set disagrees with the approved protocol.")
    attacks = keyed(read_jsonl(attacked_inputs))
    answerable = {qid for qid in gold if gold[qid]["ANSWERABLE"] == "Y"}
    abstain = {qid: float(qid not in answerable) for qid in gold}
    clean_scores, perturbation_changes, details, input_hashes = {}, {}, [], {}
    for group in summary["groups"]:
        model = group["model"]
        if group["labels"] != 16 or sorted(run["seed"] for run in group["runs"]) != list(range(42, 47)):
            parser.error("Each group must cover 16 labels and seeds 42 through 46.")
        clean_scores[model] = {}
        perturbation_changes[model] = defaultdict(dict)
        for run in group["runs"]:
            seed, root = run["seed"], args.runs / run["run_id"]
            predictions_path = root / "predictions.jsonl"
            pairs_path = root / "robustness/paired_scores.jsonl"
            predictions = unique_index(read_jsonl(predictions_path), "question_id")
            pairs = keyed(read_jsonl(pairs_path))
            metrics = read_json(root / "metrics.json")
            threshold = metrics["threshold"]
            scores = {qid: score(gold[qid], row, threshold)["character_f1"] for qid, row in predictions.items()}
            hashes = {"predictions": file_hash(predictions_path), "paired_scores": file_hash(pairs_path)}
            if (predictions.keys() != gold.keys() or pairs.keys() != attacks.keys()
                    or hashes["predictions"] != read_json(root / "execution.json")["artifacts"]["predictions.jsonl"]
                    or not math.isclose(mean(scores.values()), run["character_f1"], abs_tol=1e-10)):
                parser.error(f"Unexpected prediction coverage or score in {root}.")
            input_hashes[run["run_id"]] = hashes
            clean_scores[model][seed] = scores
            for (attack, qid), row in pairs.items():
                if (row["gold_answerable"] != (qid in answerable)
                        or not math.isclose(row["clean"]["character_f1"], scores[qid], abs_tol=1e-10)):
                    parser.error(f"A paired observation disagrees with clean scoring in {root}.")
                changes = perturbation_changes[model][attack].setdefault(seed, {})
                changes[qid] = row["clean"]["character_f1"] - row["attacked"]["character_f1"]
            details.append({"model": model, "seed": seed, "character_f1": mean(scores.values()),
                            "answerable_character_f1": mean(scores[qid] for qid in answerable),
                            "unanswerable_character_f1": mean(scores[qid] for qid in gold if qid not in answerable),
                            "answer_coverage": mean(answered(row, threshold) for row in predictions.values())})

    if set(clean_scores) != {"bert", "roberta", "deberta"} or len(input_hashes) != 15:
        parser.error("Expected all three model groups.")
    rng = random.Random(42)
    clean_deltas = {}
    for model, runs in sorted(clean_scores.items()):
        clean_deltas[f"{model}_minus_always_abstain"] = paired_effect({
            seed: {qid: values[qid] - abstain[qid] for qid in gold} for seed, values in runs.items()
        }, rng)
    for left, right in itertools.combinations(sorted(clean_scores), 2):
        clean_deltas[f"{right}_minus_{left}"] = paired_effect({
            seed: {qid: clean_scores[right][seed][qid] - values[qid] for qid in gold}
            for seed, values in clean_scores[left].items()
        }, rng)
    robust = {}
    for model, groups in sorted(perturbation_changes.items()):
        robust[model] = {}
        for attack, changes in sorted(groups.items()):
            effect = paired_effect(changes, rng)
            matching = [row for run in next(group["runs"] for group in summary["groups"] if group["model"] == model)
                        for row in run["attacks"] if row["attack"] == attack]
            clean = mean(row["clean_character_f1"] for row in matching)
            robust[model][attack] = {**effect, "clean_f1": clean,
                                    "attacked_f1": mean(row["attacked_character_f1"] for row in matching),
                                    "relative_f1_drop": effect["mean"] / clean if clean else None,
                                    **{key: mean(row[key] for row in matching)
                                       for key in ("decision_flip_rate", "answer_flip_rate", "prediction_flip_rate")}}

    output = new_output(args.output)
    with (output / "per_run.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=details[0])
        writer.writeheader()
        writer.writerows(sorted(details, key=lambda row: (row["model"], row["seed"])))
    write_json(output / "paired_analysis.json", {
        "budget": 16, "seeds": list(range(42, 47)), "dev_questions": len(gold),
        "answerable_questions": len(answerable), "variants": len(attacks),
        "always_abstain_character_f1": mean(abstain.values()),
        "bootstrap_draws": 10000, "bootstrap_seed": 42,
        "verified_summary_sha256": file_hash(args.verified_summary), "input_sha256": input_hashes,
        "clean_character_f1_differences": clean_deltas, "robustness_character_f1_drop": robust,
    })


if __name__ == "__main__":
    main()
