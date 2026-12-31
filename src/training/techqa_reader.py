"""Fine-tune a QA reader from approved TechQA question IDs and candidate documents."""

import math
import random
import time

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from src.evaluation.techqa_reader import tensor_inputs, windows
from src.utils.qa_resume import PauseRun, pause_requested, save_training_state


def token_labels(offsets, gold_start, gold_end):
    covered = [i for i, offset in enumerate(offsets)
               if offset and offset[0] < gold_end and offset[1] > gold_start]
    if covered and offsets[covered[0]][0] <= gold_start and offsets[covered[-1]][1] >= gold_end:
        return covered[0], covered[-1]
    return None


def supervision(rows, documents, tokenizer, settings, seed):
    rng = random.Random(seed)
    inputs, unavailable = [], []
    for row in rows:
        qid = row["QUESTION_ID"]
        answerable = row["ANSWERABLE"] == "Y"
        gold_id = row["DOCUMENT"] if answerable else None
        other_ids = list(dict.fromkeys(doc_id for doc_id in row["DOC_IDS"] if doc_id != gold_id))
        n = min(len(other_ids), settings["negative_documents"])
        chosen = ([gold_id] if answerable else []) + rng.sample(other_ids, n)
        if not chosen or (answerable and gold_id not in row["DOC_IDS"]):
            raise ValueError(f"Missing training candidate document for {qid}.")
        texts = [(doc_id, documents[doc_id]["text"]) for doc_id in chosen]
        positives, negatives = [], []
        for doc_id, _, feature, offsets, cls in windows(
            tokenizer, row["QUESTION_TITLE"], row["QUESTION_TEXT"], texts, settings
        ):
            labels = None
            if doc_id == gold_id:
                labels = token_labels(offsets, int(row["START_OFFSET"]), int(row["END_OFFSET"]))
            if labels and labels[1] - labels[0] + 1 <= settings["max_answer_tokens"]:
                positives.append(dict(feature, start_positions=labels[0], end_positions=labels[1]))
            else:
                negatives.append(dict(feature, start_positions=cls, end_positions=cls))
        if answerable and not positives:
            unavailable.append(qid)
            continue
        if positives:
            inputs.append(rng.choice(positives))
        inputs.extend(rng.sample(negatives, min(len(negatives), settings["negative_windows"])))
    return inputs, unavailable


def train(model, features, settings, seed, device, *, checkpoint=None):
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        features, batch_size=settings["batch_size"], shuffle=True, generator=generator,
        collate_fn=lambda batch: tensor_inputs(batch, device),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    steps = settings["epochs"] * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    epoch_start, batch_start, loss_sum, examples = 0, 0, 0.0, 0
    history = []
    cuda = torch.device(device).type == "cuda"
    if checkpoint is not None and checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["rng"])
        if cuda and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        epoch_start, batch_start = state["epoch"], state["batch"]
        loss_sum, examples = state["loss_sum"], state["examples"]
        history = state["history"]
        del state
        print(f"Resumed QA training at epoch {epoch_start + 1}, batch {batch_start}.", flush=True)
        yield from history

    def save(epoch, batch, generator_state, loss_sum, examples):
        if checkpoint is None:
            return
        save_training_state(checkpoint, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "generator": generator_state,
            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if cuda else None,
            "epoch": epoch, "batch": batch, "loss_sum": loss_sum, "examples": examples, "history": history,
        })

    model.train()
    last_save = time.monotonic()
    for epoch in range(epoch_start, settings["epochs"]):
        epoch_generator = generator.get_state()
        for index, batch in enumerate(loader):
            if index < batch_start:
                continue
            stopping = checkpoint is not None and pause_requested()
            if stopping or (checkpoint is not None and time.monotonic() - last_save >= 300):
                save(epoch, index, epoch_generator, loss_sum, examples)
                last_save = time.monotonic()
            if stopping:
                raise PauseRun()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite downstream QA loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            batch_size = batch["start_positions"].numel()
            loss_sum += value * batch_size
            examples += batch_size
        entry = {"epoch": epoch + 1, "examples": examples, "mean_loss": loss_sum / examples}
        history.append(entry)
        save(epoch + 1, 0, generator.get_state(), 0.0, 0)
        last_save = time.monotonic()
        yield entry
        batch_start, loss_sum, examples = 0, 0.0, 0
