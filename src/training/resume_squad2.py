"""Run the shared SQuAD 2.0 recipe with persistent optimizer checkpoints."""

import shutil
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

from src.training.train_bert_squad2 import detect_device, evaluate_model, parse_args, prepare_squad_features, set_seed
from src.utils.qa_resume import PauseRun, atomic_json, pause_requested, save_training_state


def main():
    args = parse_args()
    if args.grad_accum_steps != 1 or args.dry_run:
        raise ValueError("Use the approved source recipe with one optimizer step per batch.")
    root = Path(args.results_dir)
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / "optimizer_state.pt"
    final = Path(args.output_model_dir)
    set_seed(args.seed)
    device = detect_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, local_files_only=True)
    print("Preparing the approved SQuAD 2.0 training and validation features.", flush=True)
    train_frame = pd.read_parquet(args.train_parquet)
    valid_frame = pd.read_parquet(args.val_parquet)
    fields = ("input_ids", "attention_mask", "token_type_ids", "start_positions", "end_positions")
    blocks = []
    for left in range(0, len(train_frame), 2048):
        if pause_requested():
            raise PauseRun()
        features = prepare_squad_features(train_frame.iloc[left:left + 2048], tokenizer, args.max_length, args.doc_stride)
        blocks.append(tuple(torch.tensor(features[key], dtype=torch.long) for key in fields))
    dataset = TensorDataset(*(torch.cat(parts) for parts in zip(*blocks)))
    del features, train_frame, blocks
    validation = prepare_squad_features(valid_frame, tokenizer, args.max_length, args.doc_stride)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name, local_files_only=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total), total)
    epoch_start = batch_start = loss_sum = 0
    history = []
    best_epoch = None
    best_f1, best_loss = float("-inf"), float("inf")
    epoch_rng = resume_rng = None
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        epoch_start, batch_start, loss_sum = state["epoch"], state["batch"], state["loss_sum"]
        history, best_epoch = state["history"], state["best_epoch"]
        best_f1, best_loss = state["best_f1"], state["best_loss"]
        epoch_rng, resume_rng = state["epoch_rng"], state["cpu_rng"]
        torch.set_rng_state(resume_rng)
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
        print(f"Resumed source training at epoch {epoch_start + 1}, batch {batch_start}/{len(loader)}.", flush=True)

    def save(epoch, batch, loss, iterator_rng):
        save_training_state(checkpoint, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "batch": batch, "loss_sum": loss, "history": history,
            "best_epoch": best_epoch, "best_f1": best_f1, "best_loss": best_loss,
            "epoch_rng": iterator_rng, "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })

    last_save = time.monotonic()
    for epoch in range(epoch_start, args.epochs):
        model.train()
        optimizer.zero_grad()
        if resume_rng is not None:
            torch.set_rng_state(epoch_rng)
        epoch_rng = torch.get_rng_state()
        batches = iter(loader)
        for _ in range(batch_start):
            next(batches)
        if batch_start:
            torch.set_rng_state(resume_rng)
        resume_rng = None
        for step, batch in enumerate(batches, start=batch_start):
            stopping = pause_requested()
            if stopping or time.monotonic() - last_save >= 300:
                save(epoch, step, loss_sum, epoch_rng)
                last_save = time.monotonic()
            if stopping:
                raise PauseRun()
            input_ids, mask, types, left, right = (item.to(device) for item in batch)
            loss = model(input_ids=input_ids, attention_mask=mask, token_type_ids=types,
                         start_positions=left, end_positions=right).loss
            loss.backward()
            loss_sum += float(loss.item())
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if (step + 1) % 100 == 0:
                print(f"Source epoch {epoch + 1}: {step + 1}/{len(loader)} batches", flush=True)
        save(epoch, len(loader), loss_sum, epoch_rng)
        if pause_requested():
            raise PauseRun()
        loss, metrics, _, _ = evaluate_model(model, validation, valid_frame, device,
                                              batch_size=args.eval_batch_size, tune_threshold=True)
        score = metrics["overall_f1"]
        history.append({"epoch": epoch + 1, "train_loss": loss_sum / len(loader),
                        "validation_loss": loss, "validation_metrics": metrics})
        if (score, -loss) > (best_f1, -best_loss):
            best_epoch, best_f1, best_loss = epoch + 1, score, loss
            best = final.with_name(final.name + f".epoch-{best_epoch}")
            if not best.is_dir():
                temporary = best.with_name(best.name + ".partial")
                if temporary.exists():
                    shutil.rmtree(temporary)
                model.save_pretrained(temporary)
                tokenizer.save_pretrained(temporary)
                temporary.rename(best)
        batch_start = loss_sum = 0
        save(epoch + 1, 0, 0, torch.get_rng_state())
        atomic_json(root / "training_log.json", history)
        print(f"Source epoch {epoch + 1} complete. Validation F1 {score:.2f}.", flush=True)
        if pause_requested():
            raise PauseRun()

    if not final.is_dir():
        final.with_name(final.name + f".epoch-{best_epoch}").rename(final)
    atomic_json(root / "metrics.json", {"best_epoch": best_epoch, "overall_f1": best_f1,
                                        "best_validation_loss": best_loss, "checkpoint_path": str(final)})


if __name__ == "__main__":
    main()
