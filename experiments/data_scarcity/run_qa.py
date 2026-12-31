"""Inventory the few-shot matrix and dispatch explicitly assigned Member 2 QA runs."""

import argparse
import csv
import platform
import subprocess
import time
from pathlib import Path

from src.data_scarcity.run_inventory import CONDITIONS, MODELS, cell, inventory, merge_results
from src.data_scarcity.sampling import BUDGETS
from src.utils.experiment_io import (
    file_hash,
    new_output,
    read_json,
    read_jsonl,
    unique_index,
    valid_run_id,
    write_json,
)
from src.utils.qa_resume import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--results-root", action="append", default=[])
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--condition", choices=CONDITIONS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--budget", type=int, choices=BUDGETS)
    parser.add_argument("--run-id")
    parser.add_argument("--checkpoint", help="Upstream QA starting checkpoint or zero-shot reader.")
    parser.add_argument("--source-calibration", type=Path,
                        help="Threshold receipt from calibration on the agreed source split.")
    parser.add_argument("--source-protocol", type=Path,
                        help="Approved source QA protocol for a 0-label run.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--runner", nargs=argparse.REMAINDER,
                        help="Approved common command. The request JSON path is appended as its final argument.")
    args = parser.parse_args()
    protocol = read_json(args.protocol)
    splits = read_json(args.splits)
    rows = inventory(protocol, splits)
    if args.runner is None:
        merge_results(rows, args.results_root, file_hash(args.protocol), file_hash(args.splits))
        output = new_output(args.output)
        summary = [{key: value for key, value in row.items() if key != "question_ids"} for row in rows]
        write_json(output / "inventory.json", summary)
        with (output / "inventory.csv").open("x", encoding="utf-8", newline="") as stream:
            columns = list(dict.fromkeys(key for row in summary for key in row))
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(summary)
        return
    if not args.runner or not args.run_id or not args.checkpoint:
        parser.error("Dispatch requires a command, run ID, and upstream checkpoint.")
    if not protocol.get("team_approved") or splits["stage"] != "protocol":
        parser.error("Dispatch requires the agreed team protocol and approved training IDs.")
    splits_hash = file_hash(args.splits)
    if protocol.get("splits_sha256") != splits_hash:
        parser.error("Split manifest does not match the approved protocol.")
    selected = [row for row in rows if cell(row) == (args.model, args.condition, args.seed, args.budget)]
    if not selected or selected[0]["owner"] != "member2" or selected[0]["status"] != "assigned":
        parser.error("Select an active cell explicitly assigned to Member 2.")
    if args.budget == 0 and not protocol.get("zero_shot_policy"):
        parser.error("Define the zero-shot reader policy before running a 0-label cell.")
    if args.source_calibration or args.source_protocol:
        if (args.budget != 0 or not args.source_calibration or not args.source_protocol
                or not args.source_calibration.is_file() or not args.source_protocol.is_file()):
            parser.error("Supply both the source protocol and calibration receipt for a 0-label run.")
        source_protocol = read_json(args.source_protocol)
        if (source_protocol.get("team_approved") is not True
                or source_protocol.get("qa_protocol_sha256") != file_hash(args.protocol)
                or not source_protocol.get("source_tuning_sha256")):
            parser.error("The source protocol must be approved and reference the agreed TechQA protocol.")
    run_id = valid_run_id(args.run_id)
    output = (Path(args.output) / run_id).resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    config = output / "request.json"
    request = {
        **selected[0], "run_id": run_id, "checkpoint": args.checkpoint,
        "protocol": str(Path(args.protocol).resolve()), "protocol_sha256": file_hash(args.protocol),
        "splits_sha256": splits_hash, "hardware": platform.platform(), "output": str(output),
        "mode": "zero_shot_inference" if args.budget == 0 else "fine_tune_and_evaluate",
        **({"source_calibration": str(args.source_calibration.resolve()),
            "source_calibration_sha256": file_hash(args.source_calibration),
            "source_protocol": str(args.source_protocol.resolve()),
            "source_protocol_sha256": file_hash(args.source_protocol)} if args.source_calibration else {}),
    }
    if args.resume and config.is_file():
        existing = read_json(config)
        if {key: value for key, value in existing.items() if key != "hardware"} != {
            key: value for key, value in request.items() if key != "hardware"
        }:
            parser.error("The saved run request does not match the current assignment.")
    else:
        (atomic_json if args.resume else write_json)(config, request)
    started = time.monotonic()
    with (output / "runner.log").open("a" if args.resume else "x", encoding="utf-8") as log:
        try:
            exit_code = subprocess.run(
                [*args.runner, str(config)], stdout=log, stderr=subprocess.STDOUT
            ).returncode
        except OSError as error:
            print(f"Unable to launch the QA runner: {error}", file=log)
            exit_code = 127
    required = ("predictions.jsonl", "metrics.json")
    missing = [artifact for artifact in required if not (output / artifact).is_file()]
    validation_error = None
    if exit_code == 0 and not missing:
        try:
            predictions = unique_index(read_jsonl(output / "predictions.jsonl"), "question_id")
            metrics = read_json(output / "metrics.json")
            if not predictions or not isinstance(metrics, dict) or not metrics:
                raise ValueError("Predictions and metrics must both be nonempty.")
        except (ValueError, KeyError, TypeError) as exc:
            validation_error = str(exc)
    (atomic_json if args.resume else write_json)(output / "execution.json", {
        "exit_code": exit_code, "missing_artifacts": missing, "validation_error": validation_error,
        "duration_seconds": time.monotonic() - started,
        "artifacts": {name: file_hash(output / name) for name in required if name not in missing},
    })
    if exit_code == 75:
        raise SystemExit(75)
    if exit_code or missing or validation_error:
        raise SystemExit(f"QA runner incomplete. See {output / 'runner.log'}")


if __name__ == "__main__":
    main()
