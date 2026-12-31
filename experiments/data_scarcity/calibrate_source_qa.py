"""Calibrate a trained source QA reader's threshold on held-out SQuAD questions."""

import argparse
import math
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.evaluation.squad_metrics import evaluate_squad_predictions, find_best_no_answer_threshold
from src.evaluation.techqa_reader import default_device, predict, require_qa_head, validate_settings
from src.utils.experiment_io import file_hash, new_output, read_json, read_jsonl, unique_index, write_json
from src.utils.qa_resume import PauseRun, append_prediction, atomic_json, pause_requested, resume_jsonl


def source_threshold(references, predictions):
    raw = {row["question_id"]: row["answer"] for row in predictions}
    differences = {row["question_id"]: -row["score"] for row in predictions}
    chosen, metrics = find_best_no_answer_threshold(references, raw, differences)
    abstain_all = math.nextafter(min(differences.values()), -math.inf)
    abstain_metrics = evaluate_squad_predictions(references, raw, abstain_all, differences)
    if abstain_metrics["overall_f1"] >= metrics["overall_f1"]:
        chosen, metrics = abstain_all, abstain_metrics
    threshold = -chosen
    if not math.isfinite(threshold):
        raise ValueError("The calibrated threshold is not finite.")
    return threshold, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-tuning", type=Path, required=True, help="Held-out SQuAD 2.0 Parquet.")
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    settings = read_json(args.settings)["qa"]
    rows = pq.read_table(args.source_tuning, columns=["id", "question", "context", "answers"]).to_pylist()
    if not rows:
        parser.error("Source calibration requires a nonempty SQuAD tuning set.")
    refs = unique_index(rows, "id")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model, loading = AutoModelForQuestionAnswering.from_pretrained(
        args.checkpoint, local_files_only=True, output_loading_info=True
    )
    require_qa_head(loading, str(args.checkpoint))
    validate_settings(tokenizer, settings)
    model.to(args.device).eval()
    output = args.output
    if args.resume:
        output.mkdir(parents=True, exist_ok=True)
    else:
        new_output(output)
    raw = output / "source_predictions.jsonl"
    checkpoint_hashes = {name: file_hash(args.checkpoint / name)
                         for name in ("model.safetensors", "config.json", "tokenizer.json")}
    inputs = {"source_tuning_sha256": file_hash(args.source_tuning), "settings_sha256": file_hash(args.settings),
              "checkpoint_sha256": checkpoint_hashes}
    saved = []
    if args.resume:
        receipt = output / "resume_inputs.json"
        if receipt.is_file() and read_json(receipt) != inputs:
            parser.error("Saved calibration rows belong to a different reader or source split.")
        if not receipt.is_file():
            if raw.exists():
                parser.error("This partial calibration has no resume receipt.")
            atomic_json(receipt, inputs)
        saved = resume_jsonl(raw, list(refs), lambda row: row["question_id"])
    with raw.open("a" if args.resume else "x", encoding="utf-8") as stream:
        for n, (qid, row) in enumerate(list(refs.items())[len(saved):], start=len(saved) + 1):
            if args.resume and pause_requested():
                raise PauseRun()
            request = {"question_id": qid, "question_title": "", "question_text": row["question"],
                       "candidate_doc_ids": [qid]}
            prediction = predict(model, tokenizer, request, {qid: {"text": row["context"]}}, settings, args.device)
            append_prediction(stream, prediction, durable=args.resume)
            if n == len(rows) or n % 100 == 0:
                print(f"Source tuning predictions: {n}/{len(rows)}", flush=True)
    threshold, metrics = source_threshold(rows, list(read_jsonl(raw)))
    (atomic_json if args.resume else write_json)(output / "source_calibration.json", {
        "checkpoint": str(args.checkpoint.resolve()), "source_question_count": len(rows),
        "selection_objective": "SQuAD 2.0 source-tuning token F1",
        "confidence": "best span logit sum minus null logit sum in the selected window",
        "zero_shot_threshold": threshold, "source_tuning_metrics": metrics,
        **inputs,
    })


if __name__ == "__main__":
    main()
