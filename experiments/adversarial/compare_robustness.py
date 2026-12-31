"""Report paired seed-level uncertainty for verified robustness score files."""

import argparse
import itertools
import random
from statistics import mean

from src.evaluation.paired_analysis import contrast, interval
from src.utils.experiment_io import file_hash, new_output, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=3, action="append", required=True,
                        metavar=("SEED", "REFERENCE_JSONL", "COMPARISON_JSONL"))
    parser.add_argument("--metric", choices=("em", "token_f1", "character_f1"), default="token_f1")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    seed_ids = [int(pair[0]) for pair in args.pair]
    if not 2 <= len(seed_ids) <= 10 or len(set(seed_ids)) != len(seed_ids) or args.draws < 1000:
        parser.error("Provide 2 to 10 distinct paired seeds and at least 1000 bootstrap draws.")
    values = {int(seed): contrast(reference, comparison, args.metric)
              for seed, reference, comparison in args.pair}
    first = values[seed_ids[0]]
    if any(first.keys() != result.keys() or any(first[attack].keys() != result[attack].keys()
           for attack in first) for result in values.values()):
        parser.error("Question and attack sets must match across seeds.")
    rng = random.Random(42)
    results = {}
    for attack, rows in first.items():
        deltas = [mean(values[seed][attack].values()) for seed in seed_ids]
        question_deltas = [mean(values[seed][attack][qid] for seed in seed_ids) for qid in rows]
        observed = mean(deltas)
        exact_signs = list(itertools.product((-1, 1), repeat=len(deltas)))
        p = mean(abs(mean(sign * delta for sign, delta in zip(signs, deltas, strict=True)))
                 >= abs(observed) - 1e-12 for signs in exact_signs)
        results[attack] = {
            "n_questions": len(rows), "comparison_minus_reference_drop": observed,
            "seed_deltas": dict(zip(seed_ids, deltas, strict=True)),
            "seed_bootstrap_95_ci": interval(deltas, args.draws, rng),
            "question_bootstrap_95_ci_at_observed_seeds": interval(question_deltas, args.draws, rng),
            "paired_seed_sign_flip_p_unadjusted": p,
        }
    output = new_output(args.output)
    write_json(output / "paired_statistics.json", {
        "metric": args.metric, "bootstrap_draws": args.draws, "bootstrap_seed": 42,
        "input_pairs": [{"seed": int(seed), "reference_sha256": file_hash(left),
                         "comparison_sha256": file_hash(right)} for seed, left, right in args.pair],
        "by_attack": results,
    })


if __name__ == "__main__":
    main()
