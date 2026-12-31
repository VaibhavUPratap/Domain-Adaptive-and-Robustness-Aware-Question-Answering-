"""Run the same TechQA reader on label-free clean or perturbed candidate inputs."""

import argparse
from pathlib import Path

from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.evaluation.techqa_reader import (
    default_device, labeled_request, predict, require_qa_head, same_reader_inputs, validate_settings,
)
from src.utils.experiment_io import file_hash, new_output, read_json, read_jsonl, unique_index, write_json, write_jsonl
from src.utils.qa_resume import PauseRun, append_prediction, atomic_json, pause_requested, resume_jsonl


def reusable_clean(args):
    run = args.reuse_clean_run
    metrics = read_json(run / "metrics.json")
    request = read_json(run / "request.json")
    if (Path(metrics["checkpoint"]).resolve() != Path(args.checkpoint).resolve() or args.revision
            or metrics["device"] != args.device or request["protocol_sha256"] != file_hash(args.settings)
            or metrics["source_sha256"]["documents"] != file_hash(args.documents)):
        raise ValueError("Clean predictions use a different checkpoint, device, protocol, or document source.")
    receipt = read_json(run / "checkpoint_receipt.json")
    checkpoint = Path(args.checkpoint)
    for key, name in (("weights_sha256", "model.safetensors"),
                      ("tokenizer_sha256", "tokenizer.json"), ("model_config_sha256", "config.json")):
        if file_hash(checkpoint / name) != receipt[key]:
            raise ValueError(f"The reader's {name} has changed since its clean evaluation.")
    source = Path(read_json(args.settings)["qa"]["evaluation_questions"])
    if file_hash(source) != metrics["source_sha256"]["evaluation_questions"]:
        raise ValueError("The clean evaluation questions have changed.")
    rows = unique_index(read_json(source), "QUESTION_ID")
    predictions = unique_index(read_jsonl(run / "predictions.jsonl"), "question_id")
    if rows.keys() != predictions.keys():
        raise ValueError("The clean prediction set does not cover its evaluation questions.")
    return rows, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--settings", required=True, help="Protocol JSON with a qa section.")
    parser.add_argument("--documents", required=True)
    parser.add_argument("--inputs", required=True, help="Label-free inference JSONL.")
    parser.add_argument("--reuse-clean-run", type=Path,
                        help="Reuse verified clean outputs only where all reader windows are identical.")
    parser.add_argument("--equivalence-plan", type=Path,
                        help="Optional checksum-bound window audit for the attacked inputs.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    settings = read_json(args.settings)["qa"]
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, revision=args.revision, use_fast=True)
    validate_settings(tokenizer, settings)
    model, loading = AutoModelForQuestionAnswering.from_pretrained(
        args.checkpoint, revision=args.revision, output_loading_info=True
    )
    require_qa_head(loading, args.checkpoint)
    model.to(args.device)
    model.eval()
    documents = read_json(args.documents)
    clean, cached = reusable_clean(args) if args.reuse_clean_run else ({}, {})
    identical = None
    if args.equivalence_plan:
        if not args.reuse_clean_run:
            parser.error("A window equivalence plan requires verified clean predictions.")
        plan = read_json(args.equivalence_plan)
        files = {
            "tokenizer": Path(args.checkpoint) / "tokenizer.json",
            "questions": settings["evaluation_questions"], "settings": args.settings,
            "documents": args.documents, "inputs": args.inputs,
        }
        if plan["source_sha256"] != {name: file_hash(path) for name, path in files.items()}:
            parser.error("The equivalence plan does not match the current tokenizer, questions, or inputs.")
        identical = {(row["question_id"], row["attack"]) for row in plan["identical_windows"]}
    output = args.output
    actual_inputs = list(read_jsonl(args.inputs))
    source_hashes = {name: file_hash(getattr(args, name)) for name in ("settings", "documents", "inputs")}
    raw = output / "predictions.jsonl"
    saved = []
    if args.resume:
        output.mkdir(parents=True, exist_ok=True)
        receipt = output / "resume_inputs.json"
        expected = {**source_hashes, "device": args.device,
                    "checkpoint": file_hash(Path(args.checkpoint) / "model.safetensors")}
        if receipt.is_file():
            if read_json(receipt) != expected:
                parser.error("Saved perturbed predictions belong to different inputs or weights.")
        else:
            if raw.exists():
                parser.error("This partial run has no resume receipt.")
            atomic_json(receipt, expected)
        def key(row):
            return row["question_id"], row.get("attack")

        saved = resume_jsonl(raw, [key(row) for row in actual_inputs], key)
        if saved:
            print(f"Resumed robustness at {len(saved)}/{len(actual_inputs)} inputs.", flush=True)
    else:
        new_output(output)
    reused = sum(bool(row.get("reused_clean")) for row in saved)

    def records():
        nonlocal reused
        for count, row in enumerate(actual_inputs[len(saved):], start=len(saved) + 1):
            if args.resume and pause_requested():
                raise PauseRun()
            qid = row["question_id"]
            if identical is not None:
                reuse = (qid, row.get("attack")) in identical
            else:
                reuse = qid in clean and same_reader_inputs(
                    tokenizer, labeled_request(clean[qid]), row, documents, settings
                )
            if reuse:
                reused += 1
                prediction = {**cached[qid], **({"attack": row["attack"]} if "attack" in row else {})}
            else:
                prediction = predict(model, tokenizer, row, documents, settings, args.device)
            if args.resume:
                prediction["reused_clean"] = reuse
            yield prediction
            if count % 25 == 0 or count == len(actual_inputs):
                print(f"Predicted {count}/{len(actual_inputs)} robustness inputs, "
                      f"including {reused} exact clean-window matches.", flush=True)

    if args.resume:
        with raw.open("a", encoding="utf-8") as stream:
            for prediction in records():
                append_prediction(stream, prediction, durable=True)
    else:
        write_jsonl(raw, records())
    (atomic_json if args.resume else write_json)(output / "prediction_run.json", {
        "checkpoint": args.checkpoint, "revision": args.revision, "device": args.device,
        "exact_clean_window_reuses": reused,
        "equivalence_plan_sha256": file_hash(args.equivalence_plan) if args.equivalence_plan else None,
        "input_sha256": source_hashes,
    })


if __name__ == "__main__":
    main()
