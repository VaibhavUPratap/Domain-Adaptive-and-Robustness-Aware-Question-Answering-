"""Combine verified official DAPT run metrics and checkpoint hashes."""

import argparse
import csv
from collections import deque
from pathlib import Path
from statistics import mean

from src.utils.experiment_io import file_hash, new_output, read_json, read_jsonl, write_json


def plot_curves(paths, records, target):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"bert": "BERT", "roberta": "RoBERTa", "deberta": "DeBERTa"}
    fig, axes = plt.subplots(len(paths), 1, sharex=True, squeeze=False, figsize=(8, 2.4 * len(paths)))
    for axis, path, record in zip(axes.flat, paths, records, strict=True):
        moving = deque(maxlen=100)
        tokens, rolling_loss = [], []
        for row in read_jsonl(path / "training.jsonl"):
            moving.append(row["loss"])
            tokens.append(row["input_tokens_seen"] / 1_000_000)
            rolling_loss.append(mean(moving))
        axis.plot(tokens, rolling_loss, color="#245782", linewidth=1.6)
        axis.set_title(f"{titles.get(record['model'], record['model'])} · seed {record['seed']}", loc="left")
        axis.set_ylabel("Training loss")
        axis.grid(axis="y", alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("Training input tokens (millions)")
    fig.suptitle("DAPT training curves · trailing 100-step mean")
    fig.tight_layout()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True)
    parser.add_argument("--plot", type=Path, help="Optional PNG of smoothed training curves.")
    args = parser.parse_args()
    records = []
    protocol = None
    seen = set()
    for path in args.run:
        run = read_json(path / "run.json")
        metrics = read_json(path / "mlm_metrics.json")
        verified = read_json(path / "verification.json")
        if run["stage"] != "official" or verified["run_id"] != run["run_id"]:
            parser.error(f"{path} is not a verified official run.")
        identity = run["model"], run["seed"]
        if identity in seen:
            parser.error(f"Duplicate model and seed: {identity}")
        seen.add(identity)
        comparison = run["config"], run["corpus_manifest_sha256"]
        if protocol is None:
            protocol = comparison
        elif protocol != comparison:
            parser.error("The supplied runs do not share the same corpus and MLM hyperparameters.")
        checkpoint = Path(run["checkpoint_output"]) / "model.safetensors"
        if file_hash(checkpoint) != verified["checkpoint_weights_sha256"]:
            parser.error(f"Checkpoint has changed since verification: {checkpoint}")
        records.append({
            "model": run["model"], "seed": run["seed"], "run_id": run["run_id"],
            "source_checkpoint": run["checkpoint"]["source_checkpoint"],
            "revision": run["checkpoint"]["revision"], "checkpoint": str(checkpoint.parent),
            "training_input_tokens": metrics["train_input_tokens"],
            "validation_input_tokens": metrics["validation_input_tokens"],
            "validation_masked_tokens": metrics["validation_masked_tokens"],
            "optimizer_steps": metrics["optimizer_steps"],
            "training_seconds": metrics["duration_seconds"],
            "original_mlm_validation_loss": verified["original_validation_loss"],
            "adapted_mlm_validation_loss": verified["adapted_validation_loss"],
            "mlm_loss_reduction": verified["loss_reduction"],
            "checkpoint_sha256": verified["checkpoint_weights_sha256"],
        })
    output = new_output(args.output)
    write_json(output / "summary.json", {
        "stage": "official_dapt",
        "corpus_manifest_sha256": protocol[1],
        "mlm": protocol[0],
        "comparison": "Masked-token loss before and after DAPT within each model. Vocabulary-specific losses do not rank QA readers.",
        "runs": records,
    })
    with (output / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    if args.plot:
        plot_curves(args.run, records, args.plot)
    print(f"Collected {len(records)} verified DAPT runs in {output}.")


if __name__ == "__main__":
    main()
