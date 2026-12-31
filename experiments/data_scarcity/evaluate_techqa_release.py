"""Score top-one reader predictions with the original IBM TechQA evaluator."""

import argparse
import math
import subprocess
import sys
from pathlib import Path

from src.utils.experiment_io import file_hash, new_output, read_json, read_jsonl, unique_index, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--evaluator", type=Path, default=Path("data/raw/TechQA/evaluation.py"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.threshold):
        parser.error("A finite, previously selected threshold is required.")
    gold = unique_index(read_json(args.questions), "QUESTION_ID")
    predictions = unique_index(read_jsonl(args.predictions), "question_id")
    if not gold or gold.keys() != predictions.keys():
        parser.error("Predictions must cover every evaluated question exactly once.")
    output = new_output(args.output)
    submitted = output / "top1_predictions.json"
    write_json(submitted, {
        "threshold": args.threshold,
        "predictions": {qid: [{key: row[key] for key in ("doc_id", "score", "start_offset", "end_offset")}]
                        for qid, row in predictions.items()},
    })
    scores = output / "release_evaluation.json"
    subprocess.run(
        [sys.executable, str(args.evaluator), str(args.questions), str(submitted),
         "--top_k", "1", "--out-file", str(scores)],
        check=True,
    )
    report = read_json(scores)
    write_json(output / "fixed_threshold_summary.json", {
        "fixed_threshold": args.threshold,
        "character_f1_percent": report["f1"],
        "evaluation_count": report["total"],
        "input_sha256": {key: file_hash(getattr(args, key)) for key in ("questions", "predictions", "evaluator")},
    })
    print(f"Fixed-threshold TechQA character F1: {report['f1']:.4f}% over {report['total']} questions.")


if __name__ == "__main__":
    main()
