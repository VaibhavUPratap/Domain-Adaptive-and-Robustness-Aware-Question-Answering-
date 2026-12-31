"""Report paired seed-level uncertainty for verified robustness score files."""

from statistics import mean

from src.utils.experiment_io import read_jsonl, unique_index


def contrast(left, right, metric):
    left_rows = unique_index((dict(row, key=(row["attack"], row["question_id"]))
                              for row in read_jsonl(left)), "key")
    right_rows = unique_index((dict(row, key=(row["attack"], row["question_id"]))
                               for row in read_jsonl(right)), "key")
    if not left_rows or left_rows.keys() != right_rows.keys():
        raise ValueError("Paired score sets must contain the same nonempty attack/question pairs.")
    by_attack = {}
    for attack, qid in sorted(left_rows):
        lrow, rrow = left_rows[(attack, qid)], right_rows[(attack, qid)]
        if lrow["gold_answerable"] != rrow["gold_answerable"]:
            raise ValueError(f"Different gold labels for {qid}.")
        left_drop = lrow["clean"][metric] - lrow["attacked"][metric]
        right_drop = rrow["clean"][metric] - rrow["attacked"][metric]
        by_attack.setdefault(attack, {})[qid] = right_drop - left_drop
    return by_attack


def interval(values, draws, rng):
    samples = sorted(mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [samples[int((draws - 1) * bound)] for bound in (0.025, 0.975)]
