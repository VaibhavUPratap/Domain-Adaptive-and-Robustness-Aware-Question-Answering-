"""Generate nested, answerability-balanced TechQA training manifests."""

import random


BUDGETS = (0, 16, 64, 128, 256, 600)


def generate(rows, seeds, budgets):
    groups = {label: sorted(row["QUESTION_ID"] for row in rows if row["ANSWERABLE"] == label)
              for label in ("Y", "N")}
    total = sum(map(len, groups.values()))
    if not total or total != len(rows):
        raise ValueError("Expected a nonempty training pool with Y/N answerability labels.")
    ordered = {}
    for seed in seeds:
        rng = random.Random(seed)
        yes, no = (rng.sample(group, len(group)) for group in groups.values())
        order = []
        used_yes = used_no = 0
        for size in range(1, total + 1):
            target_yes = (size * len(yes) * 2 + total) // (2 * total)
            if target_yes > used_yes:
                order.append(yes[used_yes])
                used_yes += 1
            else:
                order.append(no[used_no])
                used_no += 1
        ordered[seed] = order
    return [
        {
            "seed": seed,
            "requested_budget": budget,
            "status": "ready" if budget <= total else "unavailable",
            "question_ids": ordered[seed][:budget] if budget <= total else [],
            "reason": None if budget <= total else f"Only {total} training questions are eligible.",
        }
        for seed in seeds for budget in budgets
    ]
