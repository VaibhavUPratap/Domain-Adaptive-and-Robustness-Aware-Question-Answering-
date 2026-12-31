"""Train DAPT-initialized source readers and evaluate them on TechQA with zero target labels."""

import argparse
import subprocess
import sys
from pathlib import Path

from experiments.data_scarcity.run_assigned_dapt_qa import run, run_cell
from src.data_scarcity.run_inventory import inventory
from src.utils.experiment_io import file_hash, read_json, write_json
from src.utils.qa_resume import PauseRun, atomic_json, pause_requested


def source_start(model, checkpoint, model_root):
    if model != "roberta":
        return checkpoint
    # The shared SQuAD trainer expects segment IDs. RoBERTa uses all-zero IDs.
    compat = model_root / "roberta-dapt-source-input"
    if not compat.exists():
        compat.mkdir(parents=True)
        for path in Path(checkpoint).resolve().iterdir():
            if path.is_file() and path.name != "tokenizer_config.json":
                (compat / path.name).symlink_to(path)
        options = read_json(Path(checkpoint) / "tokenizer_config.json")
        options["model_input_names"] = ["input_ids", "attention_mask", "token_type_ids"]
        write_json(compat / "tokenizer_config.json", options)
    return compat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source-protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("results/metrics/techqa/qa"))
    parser.add_argument("--model", choices=("bert", "roberta", "deberta"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    protocol = read_json(args.protocol)
    source = read_json(args.source_protocol)
    splits = Path(protocol["splits_manifest"])
    if (protocol.get("team_approved") is not True or source.get("team_approved") is not True
            or file_hash(args.protocol) != source["qa_protocol_sha256"]
            or file_hash(splits) != protocol["splits_sha256"]):
        parser.error("Approved source and TechQA protocols and the matching split are required.")
    for key in ("source_train", "source_tuning", "trainer"):
        if file_hash(source[key]) != source[f"{key}_sha256"]:
            parser.error(f"Source input changed: {key}.")
    for key in ("evaluation_questions", "documents"):
        if file_hash(protocol["qa"][key]) != protocol["qa_input_sha256"][key]:
            parser.error(f"TechQA input changed: {key}.")
    robustness = protocol["robustness"]
    for key, digest in robustness["sha256"].items():
        if file_hash(robustness[key]) != digest:
            parser.error(f"Robustness input changed: {key}.")
    rows = [row for row in inventory(protocol, read_json(splits)) if row["condition"] == "dapt"
            and row["owner"] == "member2" and row["requested_budget"] == 0 and row["status"] == "assigned"
            and (args.model is None or row["model"] == args.model)
            and (args.seed is None or row["seed"] == args.seed)]
    rows.sort(key=lambda row: row["seed"])
    for cell in rows:
        model, seed = cell["model"], cell["seed"]
        completed = args.root / f"official-{model}-dapt-qa-0-seed{seed}" / "robustness/paired_scores.jsonl"
        if completed.is_file():
            continue
        if args.resume and pause_requested():
            raise PauseRun()
        print(f"{model} | seed {seed} | full source SQuAD training, source calibration, zero-label TechQA", flush=True)
        if not args.execute:
            continue
        name = f"{model}-dapt-squad2-seed{seed}"
        root = Path("results/metrics/techqa/source_qa") / name
        train = root / "training"
        model_root = Path("models/techqa/source_qa")
        checkpoint = model_root / name
        initial = protocol["dapt_checkpoint"][model]
        receipt_base = {"model": model, "seed": seed, "dapt_checkpoint": initial,
                        "dapt_weights_sha256": file_hash(Path(initial) / "model.safetensors"),
                        "source_protocol_sha256": file_hash(args.source_protocol)}
        if not (root / "source_training_receipt.json").is_file():
            root.mkdir(parents=True, exist_ok=args.resume)
            if args.resume:
                manifest = root / "source_training_request.json"
                if manifest.is_file() and read_json(manifest) != receipt_base:
                    parser.error(f"The saved source continuation uses different inputs for {name}.")
                if not manifest.is_file():
                    atomic_json(manifest, receipt_base)
            start = source_start(model, initial, Path("models/techqa/source_inputs") if args.resume else model_root)
            trainer = ("-m", "src.training.resume_squad2") if args.resume else (source["trainer"],)
            with (root / "source_training.log").open("a" if args.resume else "x") as log:
                result = subprocess.run([
                    sys.executable, "-u", *trainer, "--model-name", str(start),
                    "--train-parquet", source["source_train"], "--val-parquet", source["source_tuning"],
                    "--output-model-dir", str(checkpoint), "--results-dir", str(train),
                    "--seed", str(seed), "--local-files-only", *source["trainer_args"],
                ], stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 75:
                raise PauseRun()
            result.check_returncode()
            (atomic_json if args.resume else write_json)(root / "source_training_receipt.json", {
                **receipt_base,
                "source_weights_sha256": file_hash(checkpoint / "model.safetensors"),
            })
        if args.resume:
            (train / "optimizer_state.pt").unlink(missing_ok=True)
        receipt = read_json(root / "source_training_receipt.json")
        if (receipt["source_protocol_sha256"] != file_hash(args.source_protocol)
                or receipt["source_weights_sha256"] != file_hash(checkpoint / "model.safetensors")):
            parser.error(f"The source checkpoint or protocol changed for {name}.")
        calibration = root / "calibration"
        threshold_receipt = calibration / "source_calibration.json"
        if not threshold_receipt.is_file():
            run("experiments.data_scarcity.calibrate_source_qa", "--checkpoint", checkpoint,
                "--source-tuning", source["source_tuning"], "--settings", args.protocol,
                "--output", calibration, *(("--resume",) if args.resume else ()))
        run_cell(args.protocol, splits, protocol, args.root, cell, robustness,
                 source=(checkpoint, threshold_receipt, args.source_protocol), resume=args.resume)


if __name__ == "__main__":
    main()
