"""Find the training question IDs with usable answer windows for all selected readers."""

import argparse

from transformers import AutoTokenizer

from src.evaluation.techqa_reader import validate_settings, windows
from src.training.techqa_reader import token_labels
from src.utils.experiment_io import file_hash, new_output, read_json, unique_index, write_json


def has_supervision(row, docs, tokenizer, settings):
    if row["ANSWERABLE"] == "N":
        return True
    doc_id = row["DOCUMENT"]
    if doc_id not in row["DOC_IDS"]:
        raise ValueError(f"Gold document absent from candidates for {row['QUESTION_ID']}.")
    text = docs[doc_id]["text"]
    start, end = int(row["START_OFFSET"]), int(row["END_OFFSET"])
    if not 0 <= start < end <= len(text) or text[start:end] != row["ANSWER"]:
        raise ValueError(f"Invalid source training span for {row['QUESTION_ID']}.")
    for _, _, _, offsets, _ in windows(
        tokenizer, row["QUESTION_TITLE"], row["QUESTION_TEXT"], [(doc_id, text)], settings
    ):
        labels = token_labels(offsets, start, end)
        if labels and labels[1] - labels[0] + 1 <= settings["max_answer_tokens"]:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--eligible-ids", required=True)
    parser.add_argument("--settings", required=True, help="JSON with the candidate QA window settings.")
    parser.add_argument("--models", nargs="+", required=True, help="Protocol JSON files defining model checkpoints.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    settings = read_json(args.settings)["qa"]
    questions = unique_index(read_json(args.questions), "QUESTION_ID")
    ids = read_json(args.eligible_ids)
    if len(set(ids)) != len(ids) or not set(ids) <= questions.keys():
        parser.error("Eligible IDs must be unique and come from the question source.")
    docs = read_json(args.documents)
    if any(not questions[qid]["DOC_IDS"] or
           not set(questions[qid]["DOC_IDS"]) <= docs.keys() for qid in ids):
        parser.error("Some eligible questions have missing candidate documents.")
    specs = {}
    for path in args.models:
        models = read_json(path)["models"]
        if specs.keys() & models.keys():
            parser.error("Model configurations must identify each model once.")
        specs.update(models)
    report = {}
    common = set(ids)
    for key, spec in specs.items():
        tokenizer = AutoTokenizer.from_pretrained(spec["checkpoint"], revision=spec.get("revision"), use_fast=True)
        validate_settings(tokenizer, settings)
        covered = {qid for qid in ids if has_supervision(questions[qid], docs, tokenizer, settings)}
        common.intersection_update(covered)
        report[key] = {
            "source_checkpoint": spec.get("source_checkpoint", spec["checkpoint"]),
            "revision": spec.get("revision"),
            "covered": len(covered), "uncovered_ids": sorted(set(ids) - covered),
        }
    output = new_output(args.output)
    write_json(output / "common_eligible_ids.json", [qid for qid in ids if qid in common])
    write_json(output / "reader_coverage.json", {
        "stage": "proposed", "total_input_ids": len(ids), "total_common_ids": len(common), "models": report,
        "input_sha256": {key: file_hash(getattr(args, key)) for key in
                         ("questions", "documents", "eligible_ids", "settings")},
    })
    print(f"Common reader coverage: {len(common)}/{len(ids)} proposed training questions.")
    for key, row in report.items():
        print(f"{key}: {row['covered']}/{len(ids)}.")


if __name__ == "__main__":
    main()
