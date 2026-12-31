"""Continue masked language modeling with exact train and validation token budgets."""

import itertools
import json
import math
import time

import torch
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from src.utils.experiment_io import read_jsonl, write_json


def load_mlm(model_spec, *, local_files_only=False):
    checkpoint = model_spec["checkpoint"]
    kwargs = {"revision": model_spec.get("revision"), "local_files_only": local_files_only}
    overrides = model_spec.get("config_overrides", {})
    if overrides:
        kwargs["config"] = AutoConfig.from_pretrained(checkpoint, **kwargs, **overrides)
    return AutoModelForMaskedLM.from_pretrained(checkpoint, output_loading_info=True, **kwargs)


def blocks(path, tokenizer, length):
    wrappers = [tokenizer.cls_token_id, tokenizer.sep_token_id]
    if None in wrappers or tokenizer("")["input_ids"] != wrappers:
        raise ValueError("Expected a single-sequence CLS/SEP tokenizer.")
    payload = length - len(wrappers)
    if payload <= 0:
        raise ValueError("Sequence length leaves no space for document tokens.")
    buffer = []
    for row in read_jsonl(path):
        tokens = tokenizer.encode(row["text"], add_special_tokens=False, verbose=False)
        if tokenizer.sep_token_id is not None:
            tokens.append(tokenizer.sep_token_id)
        pending = buffer + tokens
        end = len(pending) - len(pending) % payload
        for pos in range(0, end, payload):
            yield [wrappers[0], *pending[pos:pos + payload], wrappers[1]]
        buffer = pending[end:]


def batches(path, tokenizer, length, batch_size, count):
    rows = blocks(path, tokenizer, length)
    for _ in range(count):
        batch = list(itertools.islice(rows, batch_size))
        if len(batch) != batch_size:
            raise ValueError(f"Corpus cannot supply the requested token budget: {path}")
        yield torch.tensor(batch, dtype=torch.long)


def mask_batch(inputs, tokenizer, generator):
    special = torch.isin(inputs, torch.tensor(tokenizer.all_special_ids))
    chosen = (torch.rand(inputs.shape, generator=generator) < 0.15) & ~special
    if not chosen.any():
        candidates = (~special).nonzero()
        if not candidates.numel():
            raise ValueError("MLM batch contains only special tokens.")
        row, column = candidates[0]
        chosen[row, column] = True
    labels = inputs.masked_fill(~chosen, -100)
    choice = torch.rand(inputs.shape, generator=generator)
    masked = inputs.masked_fill(chosen & (choice < 0.8), tokenizer.mask_token_id)
    random_positions = chosen & (choice >= 0.8) & (choice < 0.9)
    masked[random_positions] = torch.randint(len(tokenizer), inputs.shape, generator=generator)[random_positions]
    return masked, labels, int(chosen.sum())


def loss_on_batch(model, inputs, tokenizer, generator, device):
    masked, labels, targets = mask_batch(inputs, tokenizer, generator)
    loss = model(input_ids=masked.to(device), labels=labels.to(device)).loss
    if not math.isfinite(loss.item()):
        raise FloatingPointError("Non-finite MLM loss.")
    return loss, targets


def train(config, model_key, corpus, output, checkpoint, seed, device):
    started = time.monotonic()
    model_spec = config["models"][model_key]
    settings = config["mlm"]
    length, batch_size = settings["sequence_length"], settings["batch_size"]
    tokens_per_batch = length * batch_size
    train_tokens = settings["train_input_tokens"]
    eval_tokens = settings["validation_input_tokens"]
    for count in (train_tokens, eval_tokens):
        if count <= 0 or count % tokens_per_batch:
            raise ValueError("Token budgets must be positive multiples of sequence length × batch size.")
    steps = train_tokens // tokens_per_batch
    val_steps = eval_tokens // tokens_per_batch
    set_seed(seed)
    kwargs = {"revision": model_spec.get("revision")}
    tokenizer = AutoTokenizer.from_pretrained(model_spec["checkpoint"], **kwargs)
    if tokenizer.mask_token_id is None:
        raise ValueError("The tokenizer must have a mask token.")
    model, loading = load_mlm(model_spec)
    if loading["missing_keys"]:
        raise ValueError(f"Pretrained MLM checkpoint has missing parameters: {sorted(loading['missing_keys'])}")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(steps * settings.get("warmup_ratio", 0.1)), steps
    )
    train_generator = torch.Generator().manual_seed(seed)
    training = batches(corpus / "train.jsonl", tokenizer, length, batch_size, steps)
    train_loss = targets_seen = 0
    model.train()
    with (output / "training.jsonl").open("x", encoding="utf-8") as log:
        for step, inputs in enumerate(training, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss, targets = loss_on_batch(model, inputs, tokenizer, train_generator, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * targets
            targets_seen += targets
            log.write(json.dumps({"step": step, "loss": loss.item(), "masked_tokens": targets,
                                  "input_tokens_seen": step * tokens_per_batch}) + "\n")
            log.flush()
    model.eval()
    val_generator = torch.Generator().manual_seed(settings.get("validation_mask_seed", 0))
    validation = batches(corpus / "validation.jsonl", tokenizer, length, batch_size, val_steps)
    validation_loss = validation_targets = 0
    with torch.inference_mode():
        for inputs in validation:
            loss, targets = loss_on_batch(model, inputs, tokenizer, val_generator, device)
            validation_loss += loss.item() * targets
            validation_targets += targets
    tokenizer.save_pretrained(checkpoint)
    model.save_pretrained(checkpoint)
    write_json(output / "mlm_metrics.json", {
        "train_loss": train_loss / targets_seen, "validation_loss": validation_loss / validation_targets,
        "train_input_tokens": train_tokens, "validation_input_tokens": eval_tokens,
        "train_masked_tokens": targets_seen, "validation_masked_tokens": validation_targets,
        "optimizer_steps": steps, "duration_seconds": time.monotonic() - started,
        "missing_checkpoint_keys": sorted(loading.get("missing_keys", [])),
        "unexpected_checkpoint_keys": sorted(loading.get("unexpected_keys", [])),
    })
