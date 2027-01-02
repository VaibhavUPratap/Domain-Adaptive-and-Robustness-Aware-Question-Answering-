"""Verify official Member 2 QA outputs and summarize completed runs by model and budget."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from src.data_scarcity.run_inventory import inventory, merge_results
from src.utils.experiment_io import file_hash, new_output, read_json, read_jsonl, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--zero-label", action="store_true", help="Summarize zero-label runs only.")
    parser.add_argument("--budget", type=int, choices=(16, 64, 128, 256), help="Report one labelled budget.")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.zero_label and args.budget is not None:
        parser.error("Choose a labelled budget or the zero-label runs.")
    protocol = read_json(args.protocol)
    splits = Path(protocol["splits_manifest"])
    protocol_hash, split_hash = file_hash(args.protocol), file_hash(splits)
    if protocol.get("team_approved") is not True or split_hash != protocol["splits_sha256"]:
        parser.error("The approved protocol and matching split are required.")
    rows = inventory(protocol, read_json(splits))
    merge_results(rows, (args.runs,), protocol_hash, split_hash)
    owned = [row for row in rows if row["owner"] == "member2" and row["condition"] == "dapt"
             and row["status"] != "excluded" and (row["requested_budget"] == 0) == args.zero_label
             and (args.budget is None or row["requested_budget"] == args.budget)]
    grouped = defaultdict(list)
    expected_pairs = {(row["attack"], row["question_id"])
                      for row in read_jsonl(protocol["robustness"]["attacked_inputs"])}
    expected_eval = len(read_json(protocol["qa"]["evaluation_questions"]))
    for row in owned:
        if row["status"] != "verified":
            continue
        root = Path(row["metrics_path"]).parent
        paired_path = root / "robustness/paired_scores.jsonl"
        if not paired_path.is_file():
            continue
        paired = list(read_jsonl(paired_path))
        if len(paired) != len(expected_pairs):
            continue
        pair_ids = {(item["attack"], item["question_id"]) for item in paired}
        if pair_ids != expected_pairs:
            parser.error(f"{root} has different clean and perturbed pairs from the approved set.")
        metrics = read_json(root / "metrics.json")
        robustness = read_json(root / "robustness/robustness.json")
        release = read_json(root / "release_evaluation/fixed_threshold_summary.json")
        clean_hash = file_hash(root / "predictions.jsonl")
        source_keys = ("evaluation_questions", "documents") if args.zero_label else protocol["qa_input_sha256"]
        expected_hashes = {key: protocol["qa_input_sha256"][key] for key in source_keys}
        if (metrics["stage"] != "official" or metrics["evaluation_count"] != expected_eval
                or metrics["supervised_question_count"] != row["requested_budget"]
                or metrics["source_sha256"] != expected_hashes
                or not metrics["threshold"] == robustness["threshold"] == release["fixed_threshold"]
                or clean_hash != robustness["input_sha256"]["clean"]
                or clean_hash != release["input_sha256"]["predictions"]
                or file_hash(root / "attacked_predictions/predictions.jsonl") != robustness["input_sha256"]["attacked"]
                or not math.isclose(metrics["evaluation"]["character_f1"],
                                    release["character_f1_percent"] / 100, abs_tol=1e-10)):
            parser.error(f"{root} has inconsistent training or evaluation artifacts.")
        grouped[row["model"], row["requested_budget"]].append({
            "seed": row["seed"], "run_id": row["run_id"],
            "character_f1": release["character_f1_percent"] / 100, "attacks": robustness["by_attack"],
        })
    completed = sum(map(len, grouped.values()))
    if args.require_complete and completed != len(owned):
        parser.error(f"{completed}/{len(owned)} runs have complete, verified artifacts.")
    output = new_output(args.output)
    scores, attacks = [], []
    for (model, budget), runs in sorted(grouped.items()):
        values = [row["character_f1"] for row in runs]
        label = {"model": model, "labels": budget, "seed_count": len(runs)}
        scores.append({**label, "character_f1_mean": mean(values),
                       "character_f1_std": stdev(values) if len(values) > 1 else None})
        by_attack = defaultdict(list)
        for run in runs:
            for attack in run["attacks"]:
                by_attack[attack["attack"]].append(attack)
        for attack, results in sorted(by_attack.items()):
            attacks.append({**label, "attack": attack, "pairs_per_seed": results[0]["n"], **{
                f"{field}_mean": mean(row[field] for row in results) for field in
                ("clean_character_f1", "attacked_character_f1", "drop_character_f1", "prediction_flip_rate")
            }})
    write_json(output / "summary.json", {
        "protocol_sha256": protocol_hash, "complete": completed, "assigned": len(owned),
        "groups": [{"model": model, "labels": budget, "runs": runs}
                   for (model, budget), runs in sorted(grouped.items())],
    })
    for filename, report in (("clean.csv", scores), ("robustness.csv", attacks)):
        if report:
            with (output / filename).open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=report[0].keys())
                writer.writeheader()
                writer.writerows(report)
    print(f"{completed}/{len(owned)} Member 2 runs verified.")


if __name__ == "__main__":
    main()
