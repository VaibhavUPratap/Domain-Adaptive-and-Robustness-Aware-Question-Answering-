"""Recompute held-out MLM loss from an original and an adapted checkpoint."""

import argparse
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from src.domain_adaptation.dapt import batches, load_mlm, loss_on_batch
from src.utils.experiment_io import file_hash, read_json, read_jsonl, write_json


def validate_training(run, metrics, log):
    settings = run["config"]
    batch_tokens = settings["sequence_length"] * settings["batch_size"]
    expected = settings["train_input_tokens"] // batch_tokens
    if len(log) != expected or metrics["optimizer_steps"] != expected:
        raise ValueError("Training log and completed step count disagree with the protocol.")
    if metrics["train_input_tokens"] != settings["train_input_tokens"]:
        raise ValueError("The logged training token budget disagrees with the protocol.")
    if metrics["validation_input_tokens"] != settings["validation_input_tokens"]:
        raise ValueError("The logged validation token budget disagrees with the protocol.")
    total_loss = masked = 0
    for step, entry in enumerate(log, start=1):
        if entry["step"] != step or entry["input_tokens_seen"] != step * batch_tokens:
            raise ValueError(f"Invalid step order or token count in the training log at step {step}.")
        if not math.isfinite(entry["loss"]) or entry["masked_tokens"] < 1:
            raise ValueError(f"Invalid loss or supervised masked-token count at step {step}.")
        total_loss += entry["loss"] * entry["masked_tokens"]
        masked += entry["masked_tokens"]
    if masked != metrics["train_masked_tokens"] or not math.isclose(
        total_loss / masked, metrics["train_loss"], rel_tol=1e-7, abs_tol=1e-7
    ):
        raise ValueError("The reported training loss disagrees with the training log.")
    if metrics["missing_checkpoint_keys"]:
        raise ValueError("Initial weights had missing parameters. Review the run before comparing pretrained losses.")


def validation_loss(path, model_spec, settings, device):
    kwargs = {"revision": model_spec.get("revision"), "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(model_spec["checkpoint"], **kwargs)
    model, loading = load_mlm(model_spec, local_files_only=True)
    if loading["missing_keys"]:
        raise ValueError(f"Incomplete MLM checkpoint {model_spec['checkpoint']}: {loading['missing_keys']}")
    model.to(device).eval()
    batch_tokens = settings["sequence_length"] * settings["batch_size"]
    count = settings["validation_input_tokens"] // batch_tokens
    generator = torch.Generator().manual_seed(settings["validation_mask_seed"])
    loss = selected = 0
    with torch.inference_mode():
        for inputs in batches(path, tokenizer, settings["sequence_length"], settings["batch_size"], count):
            value, targets = loss_on_batch(model, inputs, tokenizer, generator, device)
            loss += value.item() * targets
            selected += targets
    return loss / selected, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    root = args.run
    output = root / "verification.json"
    if output.exists():
        parser.error(f"Verification already exists at {output}.")
    run = read_json(root / "run.json")
    metrics = read_json(root / "mlm_metrics.json")
    log = list(read_jsonl(root / "training.jsonl"))
    validate_training(run, metrics, log)
    corpus_manifest = args.corpus / "corpus.json"
    if file_hash(corpus_manifest) != run["corpus_manifest_sha256"]:
        parser.error("Corpus manifest differs from the recorded run.")
    path = args.corpus / "validation.jsonl"
    corpus = read_json(corpus_manifest)
    if file_hash(path) != corpus["statistics"]["validation"]["file_sha256"]:
        parser.error("Validation corpus differs from the recorded manifest.")
    before, original_targets = validation_loss(path, run["checkpoint"], run["config"], args.device)
    after, adapted_targets = validation_loss(
        path, {"checkpoint": run["checkpoint_output"]}, run["config"], args.device
    )
    if original_targets != adapted_targets or adapted_targets != metrics["validation_masked_tokens"]:
        raise ValueError("Reloaded checkpoints did not score the same fixed mask targets.")
    if abs(after - metrics["validation_loss"]) > 0.01:
        raise ValueError(f"Reloaded validation loss {after:.6f} disagrees with the saved run.")
    write_json(output, {
        "run_id": run["run_id"], "device": args.device,
        "validation_input_tokens": metrics["validation_input_tokens"],
        "validation_masked_tokens": adapted_targets,
        "original_validation_loss": before, "adapted_validation_loss": after,
        "loss_reduction": before - after,
        "checkpoint_weights_sha256": file_hash(Path(run["checkpoint_output"]) / "model.safetensors"),
    })
    print(f"{run['model']}: original loss {before:.4f}, adapted loss {after:.4f}; checkpoint verified.")


if __name__ == "__main__":
    main()
