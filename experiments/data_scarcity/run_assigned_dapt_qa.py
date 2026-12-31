"""Run an approved batch of Person 2's labelled DAPT QA and robustness cells."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from src.data_scarcity.run_inventory import inventory
from src.utils.experiment_io import file_hash, read_json
from src.utils.qa_resume import PauseRun, pause_requested


def run(module, *args):
    result = subprocess.run([sys.executable, "-m", module, *(str(arg) for arg in args)])
    if result.returncode == 75:
        raise PauseRun()
    result.check_returncode()


def run_cell(protocol, split_path, config, root, cell, robustness, *, source=None, resume=False):
    model, seed, budget = cell["model"], cell["seed"], cell["requested_budget"]
    run_id = f"official-{model}-dapt-qa-{budget}-seed{seed}"
    output = root / run_id
    execution_path = output / "execution.json"
    if not output.exists() or (resume and (not execution_path.is_file() or read_json(execution_path)["exit_code"])):
        checkpoint = source[0] if source else config["dapt_checkpoint"][model]
        source_args = ("--source-calibration", source[1], "--source-protocol", source[2]) if source else ()
        resume_args = ("--resume",) if resume else ()
        run(
            "experiments.data_scarcity.run_qa", "--protocol", protocol, "--splits", split_path,
            "--output", root, "--condition", "dapt", "--model", model, "--budget", budget,
            "--seed", seed, "--run-id", run_id, "--checkpoint", checkpoint, *source_args, *resume_args,
            "--runner", sys.executable, "-m", "experiments.data_scarcity.train_techqa_reader", *resume_args,
        )
    request = read_json(output / "request.json")
    execution = read_json(execution_path)
    if (execution["exit_code"] or execution["validation_error"] or execution["missing_artifacts"]
            or request["protocol_sha256"] != file_hash(protocol)
            or request["splits_sha256"] != file_hash(split_path)):
        raise ValueError(f"{run_id} is incomplete or belongs to a different protocol. Inspect its run log.")
    if source and (request.get("source_calibration_sha256") != file_hash(source[1])
                   or request.get("source_protocol_sha256") != file_hash(source[2])):
        raise ValueError(f"{run_id} belongs to a different source calibration or protocol.")
    for name in ("metrics.json", "predictions.jsonl"):
        if file_hash(output / name) != execution["artifacts"][name]:
            raise ValueError(f"{run_id} has changed {name} after evaluation.")
    metrics = read_json(output / "metrics.json")
    questions = config["qa"]["evaluation_questions"]
    documents = config["qa"]["documents"]
    def report(destination, module, *args):
        if resume and pause_requested():
            raise PauseRun()
        temporary = destination.with_name(destination.name + ".partial") if resume else destination
        if resume and temporary.exists():
            shutil.rmtree(temporary)
        run(module, *args, "--output", temporary)
        if resume:
            temporary.rename(destination)

    if not (output / "release_evaluation/fixed_threshold_summary.json").is_file():
        report(
            output / "release_evaluation", "experiments.data_scarcity.evaluate_techqa_release", "--questions", questions,
            "--predictions", output / "predictions.jsonl", "--threshold", metrics["threshold"],
        )
    attacked = output / "attacked_predictions"
    if not (attacked / "prediction_run.json").is_file():
        if resume and pause_requested():
            raise PauseRun()
        run(
            "experiments.adversarial.predict_techqa", "--checkpoint", metrics["checkpoint"],
            "--settings", protocol, "--documents", documents, "--device", metrics["device"],
            "--inputs", robustness["attacked_inputs"], "--reuse-clean-run", output, "--output", attacked,
            *(("--resume",) if resume else ()),
        )
    if not (output / "robustness/paired_scores.jsonl").is_file():
        report(
            output / "robustness", "experiments.adversarial.score_robustness", "--questions", questions, "--documents", documents,
            "--patches", robustness["patches"], "--review", robustness["review"],
            "--clean", output / "predictions.jsonl", "--attacked", attacked / "predictions.jsonl",
            "--threshold", metrics["threshold"],
        )
    print(f"Completed clean and paired robustness evaluation for {run_id}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("results/metrics/techqa/qa"))
    parser.add_argument("--model", choices=("bert", "roberta", "deberta"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--budget", type=int, choices=(16, 64, 128, 256))
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--execute", action="store_true", help="Run the selected batch after protocol approval.")
    parser.add_argument("--resume", action="store_true", help="Resume from durable checkpoints and prediction journals.")
    args = parser.parse_args()
    protocol = args.protocol.resolve()
    config = read_json(protocol)
    split_path = Path(config["splits_manifest"])
    if file_hash(split_path) != config["splits_sha256"]:
        parser.error("The split hash differs from the protocol.")
    if args.limit < 1:
        parser.error("Select a positive run limit.")
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("The shard index must be between zero and the shard count minus one.")
    rows = [
        row for row in inventory(config, read_json(split_path))
        if row["condition"] == "dapt" and row["owner"] == "member2"
        and row["status"] == "assigned" and row["requested_budget"] > 0
        and (args.model is None or row["model"] == args.model)
        and (args.seed is None or row["seed"] == args.seed)
        and (args.budget is None or row["requested_budget"] == args.budget)
    ]
    model_order = {key: pos for pos, key in enumerate(("bert", "roberta", "deberta"))}
    rows.sort(key=lambda cell: (cell["requested_budget"], cell["seed"], model_order[cell["model"]]))
    rows = rows[args.shard_index::args.shard_count]
    pending = [
        row for row in rows if not (
            args.root / f"official-{row['model']}-dapt-qa-{row['requested_budget']}-seed{row['seed']}"
            / "robustness/paired_scores.jsonl"
        ).is_file()
    ]
    batch = pending[:args.limit]
    print(f"{len(pending)} pending labelled DAPT cells, {len(batch)} in this batch.", flush=True)
    for row in batch:
        print(f"{row['model']} | {row['requested_budget']} labels | seed {row['seed']}", flush=True)
    if not args.execute or not batch:
        return
    if config.get("team_approved") is not True:
        parser.error("An agreed team protocol is required before dispatch.")
    input_hashes = config.get("qa_input_sha256", {})
    for field in ("train_questions", "tuning_questions", "evaluation_questions", "documents"):
        path = Path(config["qa"][field])
        if not path.is_file() or file_hash(path) != input_hashes.get(field):
            parser.error(f"Restore the approved QA input and checksum for {field}: {path}")
    robustness = config.get("robustness", {})
    for field in ("patches", "review", "attacked_inputs"):
        if not robustness.get(field) or file_hash(robustness[field]) != robustness.get("sha256", {}).get(field):
            parser.error(f"Freeze the robustness {field} path and checksum in the approved protocol.")
    for cell in batch:
        if args.resume and pause_requested():
            raise PauseRun()
        run_cell(protocol, split_path, config, args.root, cell, robustness, resume=args.resume)


if __name__ == "__main__":
    main()
