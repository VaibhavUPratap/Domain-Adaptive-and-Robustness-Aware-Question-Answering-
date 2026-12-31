"""Generate nested, answerability-balanced TechQA training manifests."""

import argparse

from src.data_scarcity.sampling import BUDGETS, generate
from src.utils.experiment_io import file_hash, new_output, read_json, unique_index, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    eligible = parser.add_mutually_exclusive_group(required=True)
    eligible.add_argument("--eligible-ids", help="Frozen JSON list of allowed training question IDs.")
    eligible.add_argument("--pilot-full-train", action="store_true")
    parser.add_argument("--seeds", nargs=5, type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != 5:
        parser.error("Provide five distinct seeds.")
    rows = unique_index(read_json(args.train), "QUESTION_ID")
    ids = list(rows) if args.pilot_full_train else read_json(args.eligible_ids)
    if not isinstance(ids, list) or len(ids) != len(set(ids)) or not set(ids) <= rows.keys():
        parser.error("Eligible IDs must be a unique list contained in the training data.")
    records = generate([rows[qid] for qid in ids], args.seeds, BUDGETS)
    output = new_output(args.output)
    write_json(output / "splits.json", {
        "stage": "pilot" if args.pilot_full_train else "protocol",
        "train_sha256": file_hash(args.train),
        "eligible_ids_sha256": None if args.pilot_full_train else file_hash(args.eligible_ids),
        "eligible_count": len(ids),
        "sampling": "Nested sampling stratified by answerability, using rounded cumulative quotas",
        "seeds": args.seeds,
        "splits": records,
    })


if __name__ == "__main__":
    main()
