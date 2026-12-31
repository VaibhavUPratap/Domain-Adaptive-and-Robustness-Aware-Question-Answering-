"""Train or evaluate an extractive TechQA reader from an approved QA run request."""

import argparse
import math
import shutil
import time
from pathlib import Path
from statistics import mean

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, set_seed

from src.evaluation.robustness import check_prediction, score
from src.evaluation.techqa_reader import (
    default_device, labeled_request, predict, require_qa_head, select_threshold, validate_settings,
)
from src.training.techqa_reader import supervision, train
from src.utils.experiment_io import file_hash, read_json, read_jsonl, unique_index, write_json
from src.utils.qa_resume import PauseRun, append_prediction, atomic_json, pause_requested, resume_jsonl


def predict_split(model, tokenizer, rows, documents, settings, device, output, *, resume=False):
    saved = resume_jsonl(output, list(rows), lambda row: row["question_id"]) if resume else []
    if saved:
        print(f"{output.stem}: resumed at {len(saved)}/{len(rows)} questions", flush=True)
    with output.open("a" if resume else "x", encoding="utf-8") as stream:
        for count, gold in enumerate(list(rows.values())[len(saved):], start=len(saved) + 1):
            if resume and pause_requested():
                raise PauseRun()
            row = predict(model, tokenizer, labeled_request(gold), documents, settings, device)
            check_prediction(gold, row, documents)
            append_prediction(stream, row, durable=resume)
            if count == len(rows) or count % 10 == 0:
                print(f"{output.stem}: {count}/{len(rows)} questions", flush=True)

    return list(read_jsonl(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--resume", action="store_true", help="Persist and resume training and predictions.")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--pilot", action="store_true", help="Run a local QA pipeline check with a draft protocol.")
    stage.add_argument("--provisional", action="store_true",
                       help="Execute a full evaluation under a draft protocol and label the result provisional.")
    args = parser.parse_args()
    request = read_json(args.request)
    protocol_file = Path(request["protocol"])
    protocol = read_json(protocol_file)
    if file_hash(protocol_file) != request["protocol_sha256"]:
        parser.error("The protocol has changed since the run request was created.")
    if protocol.get("team_approved") is not True and not (args.pilot or args.provisional):
        parser.error("An agreed team protocol is required for official QA experiments.")
    settings = protocol["qa"]
    output = Path(request["output"]).resolve()
    if output != args.request.resolve().parent:
        parser.error("Request and run output must use the same directory.")
    zero_shot = request["mode"] == "zero_shot_inference"
    train_rows = {} if zero_shot else unique_index(read_json(settings["train_questions"]), "QUESTION_ID")
    tuning = {} if zero_shot else unique_index(read_json(settings["tuning_questions"]), "QUESTION_ID")
    evaluation = unique_index(read_json(settings["evaluation_questions"]), "QUESTION_ID")
    train_ids = request["question_ids"]
    if not set(train_ids) <= train_rows.keys() or set(train_ids) & (tuning.keys() | evaluation.keys()):
        parser.error("Training IDs must come from the training set and exclude tuning/evaluation IDs.")
    if not evaluation or (not zero_shot and (not tuning or tuning.keys() & evaluation.keys())):
        parser.error("Provide disjoint tuning and evaluation sets for labelled training.")
    if zero_shot != (len(train_ids) == 0) or len(train_ids) != request["requested_budget"]:
        parser.error("The training IDs do not match the assigned label budget.")
    if zero_shot:
        threshold = settings.get("zero_shot_threshold")
        if receipt := request.get("source_calibration"):
            if (file_hash(receipt) != request["source_calibration_sha256"]
                    or file_hash(request["source_protocol"]) != request["source_protocol_sha256"]):
                parser.error("The source calibration receipt or protocol has changed since dispatch.")
            calibration = read_json(receipt)
            source_protocol = read_json(request["source_protocol"])
            checkpoint_path = Path(request["checkpoint"])
            hashes = {name: file_hash(checkpoint_path / name)
                      for name in ("model.safetensors", "config.json", "tokenizer.json")}
            if (calibration["checkpoint_sha256"] != hashes
                    or calibration["settings_sha256"] != request["protocol_sha256"]
                    or source_protocol.get("team_approved") is not True
                    or source_protocol.get("qa_protocol_sha256") != request["protocol_sha256"]
                    or calibration["source_tuning_sha256"] != source_protocol.get("source_tuning_sha256")):
                parser.error("The source calibration does not match the approved split, reader, and settings.")
            threshold = calibration["zero_shot_threshold"]
        if type(threshold) not in {int, float} or not math.isfinite(threshold):
            parser.error("A zero-label run requires an approved fixed source threshold.")
    else:
        if settings.get("uncovered_answer_policy") not in {"error", "record"}:
            parser.error("Set the approved uncovered answer policy to error or record.")
        for key in ("negative_documents", "negative_windows", "batch_size", "epochs"):
            if type(settings[key]) is not int or settings[key] < 1:
                parser.error(f"{key} must be a positive integer for the common reader.")

    device = settings.get("device") or default_device()
    start = time.monotonic()
    set_seed(request["seed"])
    checkpoint = request["checkpoint"]
    revision = protocol.get("reader_revisions", {}).get(checkpoint)
    checkpoint_dest = Path(settings["checkpoint_root"]) / request["run_id"]
    trained = args.resume and not zero_shot and (checkpoint_dest / "training_receipt.json").is_file()
    model_path = str(checkpoint_dest) if trained else checkpoint
    load_revision = None if trained else revision
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=load_revision, use_fast=True)
    model, loading = AutoModelForQuestionAnswering.from_pretrained(
        model_path, revision=load_revision, output_loading_info=True
    )
    validate_settings(tokenizer, settings)
    model.to(device)
    documents = read_json(settings["documents"])

    uncovered = []
    epochs = []
    features = []
    save_json = atomic_json if args.resume else write_json
    training_state = output / "training_state.pt" if args.resume else None
    if zero_shot:
        require_qa_head(loading, checkpoint)
    elif trained:
        require_qa_head(loading, model_path)
        receipt = read_json(checkpoint_dest / "training_receipt.json")
        if receipt["request_sha256"] != file_hash(args.request):
            parser.error("The saved reader belongs to a different training request.")
        checkpoint, epochs = model_path, receipt["epochs"]
        uncovered = read_json(output / "training_coverage.json")["uncovered_answerable_question_ids"]
        print("Loaded the completed reader checkpoint. Resuming evaluation.", flush=True)
    else:
        features, uncovered = supervision(
            [train_rows[qid] for qid in train_ids], documents, tokenizer, settings, request["seed"]
        )
        save_json(output / "training_coverage.json", {
            "requested_questions": len(train_ids),
            "supervised_questions": len(train_ids) - len(uncovered),
            "uncovered_answerable_question_ids": uncovered,
            "training_features": len(features),
        })
        if uncovered and settings["uncovered_answer_policy"] == "error":
            raise ValueError("Some training spans cannot fit. See training_coverage.json.")
        if not features:
            raise ValueError("No valid training features for this budget.")
        for entry in train(model, features, settings, request["seed"], device, checkpoint=training_state):
            print(entry, flush=True)
            epochs.append(entry)
        destination = checkpoint_dest.with_name(checkpoint_dest.name + ".partial") if args.resume else checkpoint_dest
        if args.resume and destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True, exist_ok=False)
        tokenizer.save_pretrained(destination)
        model.save_pretrained(destination)
        if args.resume:
            atomic_json(destination / "training_receipt.json", {
                "request_sha256": file_hash(args.request), "epochs": epochs,
            })
            destination.rename(checkpoint_dest)
        checkpoint = str(checkpoint_dest)

    checkpoint_path = Path(checkpoint)
    checkpoint_files = {
        "weights_sha256": checkpoint_path / "model.safetensors",
        "tokenizer_sha256": checkpoint_path / "tokenizer.json",
        "model_config_sha256": checkpoint_path / "config.json",
    }
    if all(path.is_file() for path in checkpoint_files.values()):
        save_json(output / "checkpoint_receipt.json", {
            key: file_hash(path) for key, path in checkpoint_files.items()
        })
    if training_state is not None:
        training_state.unlink(missing_ok=True)

    model.eval()
    tuning_f1 = None
    if not zero_shot:
        tuning_predictions = predict_split(model, tokenizer, tuning, documents, settings, device,
                                           output / "tuning_predictions.jsonl", resume=args.resume)
        threshold, tuning_f1 = select_threshold(tuning, tuning_predictions)
        if not math.isfinite(threshold):
            raise FloatingPointError("The selected answerability threshold is not finite.")
    predictions = predict_split(model, tokenizer, evaluation, documents, settings, device,
                                output / "predictions.jsonl", resume=args.resume)
    scores = [score(evaluation[row["question_id"]], row, threshold) for row in predictions]
    input_keys = ["evaluation_questions", "documents"]
    if not zero_shot:
        input_keys.extend(("train_questions", "tuning_questions"))
    save_json(output / "metrics.json", {
        "stage": "pilot" if args.pilot else "provisional" if args.provisional else "official",
        "threshold": threshold, "tuning_character_f1": tuning_f1,
        "evaluation_count": len(predictions), "training_question_count": len(train_ids),
        "supervised_question_count": len(train_ids) - len(uncovered),
        "training": epochs, "evaluation": {key: mean(row[key] for row in scores) for key in scores[0]},
        "checkpoint": checkpoint, "input_checkpoint": request["checkpoint"], "input_revision": revision,
        "device": device, "accelerator": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
        "torch_version": str(torch.__version__), "duration_seconds": time.monotonic() - start,
        "source_sha256": {key: file_hash(settings[key]) for key in input_keys},
    })


if __name__ == "__main__":
    main()
