"""Continue masked language modeling with exact train and validation token budgets."""

import argparse
import platform
from pathlib import Path

import torch
import transformers

from src.domain_adaptation.dapt import train
from src.utils.experiment_io import file_hash, new_output, read_json, valid_run_id, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path,
                        help="Optional checkpoint root. The run ID is appended to this path.")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    if not args.pilot and not config.get("team_approved"):
        parser.error("An agreed team protocol is required for official experiments.")
    spec = config["models"][args.model]
    if not args.pilot and not spec.get("revision"):
        parser.error("Pin the model revision for an official experiment.")
    corpus_manifest = args.corpus / "corpus.json"
    corpus_hash = file_hash(corpus_manifest)
    if not args.pilot and config.get("corpus_manifest_sha256") != corpus_hash:
        parser.error("Corpus manifest does not match the approved protocol.")
    corpus_specs = read_json(corpus_manifest)["statistics"]
    for split in ("train", "validation"):
        if corpus_specs[split]["file_sha256"] != file_hash(args.corpus / f"{split}.jsonl"):
            parser.error(f"Corpus content does not match its manifest for {split}.")
    run_id = valid_run_id(args.run_id)
    output = new_output(args.output_root / run_id)
    checkpoint = (new_output(args.checkpoint_root / run_id)
                  if args.checkpoint_root else output / "checkpoint")
    write_json(output / "run.json", {
        "run_id": run_id, "owner": "member2", "stage": "pilot" if args.pilot else "official",
        "condition": "dapt", "model": args.model, "checkpoint": spec,
        "seed": args.seed, "config_sha256": file_hash(args.config), "config": config["mlm"],
        "corpus_manifest_sha256": corpus_hash, "device": args.device, "hardware": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__, "output": str(output),
        "checkpoint_output": str(checkpoint),
    })
    train(config, args.model, args.corpus, output, checkpoint, args.seed, args.device)


if __name__ == "__main__":
    main()
