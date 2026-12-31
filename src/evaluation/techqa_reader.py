"""Decode character-accurate spans across TechQA candidate documents."""

import math
from collections import defaultdict
from itertools import zip_longest

import torch

from src.evaluation.robustness import score


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def reader_query(tokenizer, title, question, settings):
    query = "\n".join(value for value in (title, question) if value)
    offsets = tokenizer(
        query, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )["offset_mapping"]
    query_limit = settings["max_query_tokens"]
    if len(offsets) > query_limit:
        query = query[:offsets[query_limit - 1][1]]
    return query


def windows(tokenizer, title, question, documents, settings, *, padding="max_length"):
    query = reader_query(tokenizer, title, question, settings)
    maximum = settings["sequence_length"]
    encodings = tokenizer(
        [query] * len(documents), [text for _, text in documents],
        max_length=maximum, truncation="only_second", stride=settings["stride"],
        padding=padding, return_overflowing_tokens=True, return_offsets_mapping=True,
    )
    for i, document_index in enumerate(encodings["overflow_to_sample_mapping"]):
        doc_id, text = documents[document_index]
        inputs = {name: encodings[name][i] for name in tokenizer.model_input_names if name in encodings}
        context = [
            (start, end) if side == 1 and end > start else None
            for side, (start, end) in zip(encodings.sequence_ids(i), encodings["offset_mapping"][i], strict=True)
        ]
        yield doc_id, text, inputs, context, inputs["input_ids"].index(tokenizer.cls_token_id)


def tensor_inputs(features, device):
    return {
        name: torch.tensor([feature[name] for feature in features], dtype=torch.long).to(device)
        for name in features[0]
    }


def best_windows(start_logits, end_logits, features, max_answer_tokens):
    size = start_logits.shape[1]
    positions = torch.arange(size, device=start_logits.device)
    length = positions[None, :] - positions[:, None] + 1
    allowable_length = (length > 0) & (length <= max_answer_tokens)
    context_mask = torch.tensor(
        [[offset is not None for offset in feature[3]] + [False] * (size - len(feature[3]))
         for feature in features],
        dtype=torch.bool,
        device=start_logits.device,
    )
    valid = allowable_length & context_mask[:, :, None] & context_mask[:, None, :]
    span = start_logits[:, :, None] + end_logits[:, None, :]
    best_scores, indices = span.masked_fill(~valid, -torch.inf).flatten(start_dim=1).max(dim=1)
    cls = torch.tensor([[feature[4]] for feature in features], device=start_logits.device)
    null_scores = (start_logits + end_logits).gather(1, cls).squeeze(1)
    margins = (best_scores - null_scores).tolist()
    for margin, index, (doc_id, text, _, offsets, _) in zip(margins, indices.tolist(), features, strict=True):
        start, end = divmod(index, size)
        if offsets[start] is None or offsets[end] is None or margin == -float("inf"):
            continue
        if not math.isfinite(margin):
            raise FloatingPointError(f"Non-finite answer score for candidate document {doc_id}.")
        left, right = offsets[start][0], offsets[end][1]
        yield {"doc_id": doc_id, "start_offset": left, "end_offset": right,
               "answer": text[left:right], "score": margin}


def labeled_request(row):
    return {"question_id": row["QUESTION_ID"], "question_title": row["QUESTION_TITLE"],
            "question_text": row["QUESTION_TEXT"], "candidate_doc_ids": row["DOC_IDS"]}


def same_reader_inputs(tokenizer, clean, attacked, documents, settings):
    """Check exact model inputs and context offsets before reusing a clean prediction."""
    if attacked.get("append_to_document") or clean["candidate_doc_ids"] != attacked["candidate_doc_ids"]:
        return False
    queries = [
        reader_query(tokenizer, row["question_title"], row["question_text"], settings)
        for row in (clean, attacked)
    ]
    left, right = tokenizer(queries, add_special_tokens=False, verbose=False)["input_ids"]
    if left != right:
        return False
    if queries[0] == queries[1]:
        return True
    texts = [(doc_id, documents[doc_id]["text"]) for doc_id in dict.fromkeys(clean["candidate_doc_ids"])]
    baseline = windows(tokenizer, clean["question_title"], clean["question_text"], texts, settings,
                       padding=False)
    variant = windows(tokenizer, attacked["question_title"], attacked["question_text"], texts, settings,
                      padding=False)
    return all(a == b for a, b in zip_longest(baseline, variant))


@torch.inference_mode()
def predict(model, tokenizer, row, documents, settings, device):
    qid = row["question_id"]
    best = {"doc_id": "", "start_offset": -1, "end_offset": -1, "answer": "", "score": 0.0}
    candidate_ids = list(dict.fromkeys(row["candidate_doc_ids"]))
    append = row.get("append_to_document")
    if append and append["document_id"] not in candidate_ids:
        raise ValueError(f"Invalid appended candidate document for {qid}.")
    batch_size = settings["eval_batch_size"]
    document_batch_size = max(16, batch_size)
    for left in range(0, len(candidate_ids), document_batch_size):
        texts = []
        for doc_id in candidate_ids[left:left + document_batch_size]:
            text = documents[doc_id]["text"]
            if append and doc_id == append["document_id"]:
                text += append["text"]
            texts.append((doc_id, text))
        features = list(windows(tokenizer, row["question_title"], row["question_text"], texts, settings,
                                padding=False))
        for start in range(0, len(features), batch_size):
            batch = features[start:start + batch_size]
            inputs = tokenizer.pad(
                [entry[2] for entry in batch],
                padding=True,
                pad_to_multiple_of=16 if settings["sequence_length"] % 16 == 0 else None,
                return_tensors="pt",
            )
            predictions = model(**inputs.to(device))
            for candidate in best_windows(
                predictions.start_logits, predictions.end_logits, batch, settings["max_answer_tokens"]
            ):
                if not best["answer"] or candidate["score"] > best["score"]:
                    best = candidate
    return {"question_id": qid, **best, **({"attack": row["attack"]} if "attack" in row else {})}


def validate_settings(tokenizer, settings):
    if tokenizer.padding_side != "right":
        raise ValueError("TechQA span decoding requires right padding.")
    maximum = settings["sequence_length"]
    specials = tokenizer.num_special_tokens_to_add(pair=True)
    remaining = maximum - settings["max_query_tokens"] - specials
    if settings["max_query_tokens"] < 1 or not 0 <= settings["stride"] < remaining:
        raise ValueError("Query cap and stride must leave space for a context window.")
    if not 0 < settings["max_answer_tokens"] <= remaining or settings["eval_batch_size"] < 1:
        raise ValueError("Invalid maximum answer length or inference batch size.")


def require_qa_head(loading, name):
    missing = loading.get("missing_keys", [])
    if any("qa_outputs" in key for key in missing):
        raise ValueError(f"{name} is missing a trained QA head. Select a QA reader checkpoint.")


def select_threshold(gold, predictions):
    """Select the highest tied threshold among achievable character F1 scores."""
    if not predictions:
        raise ValueError("Threshold tuning requires a nonempty set of predictions.")
    updates = defaultdict(float)
    total = 0.0
    for prediction in predictions:
        row = gold[prediction["question_id"]]
        abstain_score = float(row["ANSWERABLE"] == "N")
        total += abstain_score
        if prediction["answer"].strip():
            answered_score = score(row, prediction, None)["character_f1"]
            updates[prediction["score"]] += answered_score - abstain_score
    threshold = math.nextafter(max(row["score"] for row in predictions), math.inf)
    best = total
    for value, change in sorted(updates.items(), reverse=True):
        total += change
        if total > best + 1e-12:
            threshold, best = value, total
    return threshold, best / len(predictions)
