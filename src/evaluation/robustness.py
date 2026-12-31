"""Compare clean and perturbed TechQA predictions on identical question IDs."""

import math
from collections import Counter
from statistics import mean

def tokens(text):
    # Preserve punctuation in commands, versions, and error identifiers.
    return text.casefold().split()


def answered(prediction, threshold):
    return (bool(prediction["answer"].strip()) and
            (threshold is None or prediction["score"] >= threshold))


def score(gold, prediction, threshold):
    has_answer = gold["ANSWERABLE"] == "Y"
    if not answered(prediction, threshold):
        return dict(em=float(not has_answer), token_f1=float(not has_answer),
                    character_f1=float(not has_answer), decision_correct=float(not has_answer))
    if not has_answer:
        return dict(em=0.0, token_f1=0.0, character_f1=0.0, decision_correct=0.0)
    gold_tokens = tokens(gold["ANSWER"])
    pred_tokens = tokens(prediction["answer"])
    overlap = sum((Counter(gold_tokens) & Counter(pred_tokens)).values())
    char_overlap = 0
    gold_start, gold_end = int(gold["START_OFFSET"]), int(gold["END_OFFSET"])
    if prediction["doc_id"] == gold["DOCUMENT"]:
        char_overlap = max(0, min(gold_end, prediction["end_offset"]) -
                           max(gold_start, prediction["start_offset"]))
    return {
        "em": float(bool(gold_tokens) and pred_tokens == gold_tokens),
        "token_f1": 2 * overlap / (len(gold_tokens) + len(pred_tokens)),
        "character_f1": 2 * char_overlap / (gold_end - gold_start +
                                           prediction["end_offset"] - prediction["start_offset"]),
        "decision_correct": 1.0,
    }


def check_prediction(gold, prediction, documents=None, append=None):
    qid = gold["QUESTION_ID"]
    if not math.isfinite(prediction["score"]):
        raise ValueError(f"Non-finite confidence score for {qid}.")
    answer = prediction["answer"]
    if not answer.strip():
        return
    doc_id = prediction["doc_id"]
    start, end = prediction["start_offset"], prediction["end_offset"]
    if (doc_id not in gold["DOC_IDS"] or type(start) is not int or type(end) is not int
            or not 0 <= start < end):
        raise ValueError(f"Invalid candidate document or offsets for {qid}.")
    if documents is not None:
        if doc_id not in documents:
            raise ValueError(f"Candidate document {doc_id} is missing for {qid}.")
        text = documents[doc_id]["text"]
        if append and append["document_id"] == doc_id:
            text += append["text"]
        if end > len(text) or text[start:end] != answer:
            raise ValueError(f"Prediction text does not match the candidate document slice for {qid}.")


def risks(gold, predictions):
    # Tied scores enter together. Blank predictions cannot increase coverage.
    ordered = sorted((row for row in predictions.values() if row["answer"].strip()),
                     key=lambda row: (-row["score"], row["question_id"]))
    curve = []
    cumulative_error = 0.0
    for index, row in enumerate(ordered, start=1):
        cumulative_error += 1 - score(gold[row["question_id"]], row, None)["token_f1"]
        if index == len(ordered) or row["score"] != ordered[index]["score"]:
            curve.append({"threshold": row["score"], "coverage": index / len(predictions),
                          "risk": cumulative_error / index, "answered": index})
    return curve


def aggregate(rows):
    report = {"n": len(rows), "answerable_n": sum(row["gold_answerable"] for row in rows)}
    for metric in ("em", "token_f1", "character_f1", "decision_correct"):
        clean = mean(row["clean"][metric] for row in rows)
        attacked = mean(row["attacked"][metric] for row in rows)
        report.update({f"clean_{metric}": clean, f"attacked_{metric}": attacked,
                       f"drop_{metric}": clean - attacked})
    for key in ("decision_flip", "answer_flip", "prediction_flip"):
        report[f"{key}_rate"] = mean(row[key] for row in rows)
    return report


def pair(gold, clean, attacked, threshold):
    original = answered(clean, threshold)
    modified = answered(attacked, threshold)
    decision_flip = original != modified
    answer_flip = original and modified and tokens(clean["answer"]) != tokens(attacked["answer"])
    return {
        "question_id": gold["QUESTION_ID"], "attack": attacked["attack"],
        "gold_answerable": gold["ANSWERABLE"] == "Y",
        "clean": score(gold, clean, threshold), "attacked": score(gold, attacked, threshold),
        "decision_flip": decision_flip, "answer_flip": answer_flip,
        "prediction_flip": decision_flip or answer_flip,
    }
