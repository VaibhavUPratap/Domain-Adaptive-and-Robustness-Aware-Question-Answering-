"""Inventory the few-shot matrix and dispatch explicitly assigned Member 2 QA runs."""

import itertools
from pathlib import Path

from src.data_scarcity.sampling import BUDGETS

from src.utils.experiment_io import file_hash, read_json

MODELS = ("bert", "roberta", "deberta")
CONDITIONS = ("baseline", "tapt", "dapt")


def cell(row):
    return row["model"], row["condition"], row["seed"], row["requested_budget"]


def inventory(protocol, splits):
    split_map = {(row["seed"], row["requested_budget"]): row for row in splits["splits"]}
    assignments = {}
    for row in protocol.get("assignments", []):
        key = cell(row)
        if key in assignments or key[:2] not in itertools.product(MODELS, CONDITIONS) or key[2:] not in split_map:
            raise ValueError(f"Duplicate or invalid assignment: {key}")
        if row["owner"] not in {"member1", "member2"}:
            raise ValueError(f"Unknown assignment owner: {row['owner']}")
        assignments[key] = row
    rows = []
    for model, condition, seed, budget in itertools.product(MODELS, CONDITIONS, splits["seeds"], BUDGETS):
        key = model, condition, seed, budget
        split = split_map[seed, budget]
        assignment = assignments.get(key, {})
        owner = assignment.get("owner")
        exclusion = assignment.get("exclusion_reason") or split.get("reason")
        rows.append({
            "model": model, "condition": condition, "seed": seed,
            "requested_budget": budget, "owner": owner, "exclusion_reason": exclusion,
            "status": "excluded" if exclusion else "assigned" if owner else "unassigned",
            "question_ids": split["question_ids"],
        })
    return rows


def merge_results(rows, roots, protocol_hash, splits_hash):
    by_cell = {cell(row): row for row in rows}
    completed_ids = set()
    for root in roots:
        for path in sorted(Path(root).glob("*/execution.json")):
            execution = read_json(path)
            if execution["exit_code"] or execution["missing_artifacts"] or execution.get("validation_error"):
                continue
            request = read_json(path.parent / "request.json")
            run_id = request["run_id"]
            row = by_cell.get(cell(request))
            if (not row or row["owner"] != request["owner"] or row["status"] != "assigned"
                    or run_id in completed_ids or request["protocol_sha256"] != protocol_hash
                    or request["splits_sha256"] != splits_hash):
                raise ValueError(f"Unexpected or duplicate completed result: {run_id}")
            for name in ("metrics.json", "predictions.jsonl"):
                if execution["artifacts"].get(name) != file_hash(path.parent / name):
                    raise ValueError(f"Artifact hash mismatch in {run_id}: {name}")
            completed_ids.add(run_id)
            row.update(status="verified", run_id=run_id, metrics_path=str(path.parent / "metrics.json"))
