import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.data_scarcity.sampling import BUDGETS, generate
from src.evaluation.robustness import check_prediction
from src.utils.experiment_io import file_hash


class TechQAWorkflowTests(unittest.TestCase):
    def test_strict_prediction_check_uses_the_attacked_document(self):
        gold = {"QUESTION_ID": "q1", "DOC_IDS": ["doc"]}
        documents = {"doc": {"text": "Original answer."}}
        patch = {"document_id": "doc", "text": " Distractor."}
        prediction = {
            "answer": "Distractor", "doc_id": "doc", "start_offset": 17,
            "end_offset": 27, "score": 0.8,
        }
        check_prediction(gold, prediction, documents, patch)
        with self.assertRaisesRegex(ValueError, "document slice"):
            check_prediction(gold, prediction, documents)
        with self.assertRaisesRegex(ValueError, "document slice"):
            check_prediction(gold, {**prediction, "answer": "Fabricated"}, documents, patch)

    def test_sampling_records_an_unavailable_budget(self):
        rows = [{"QUESTION_ID": str(index), "ANSWERABLE": "Y" if index % 2 else "N"}
                for index in range(30)]
        splits = generate(rows, [42], BUDGETS)
        self.assertEqual(splits, generate(list(reversed(rows)), [42], BUDGETS))
        self.assertEqual(splits[0]["question_ids"], [])
        self.assertEqual(len(splits[1]["question_ids"]), 16)
        self.assertEqual(splits[2]["status"], "unavailable")
        self.assertEqual(splits[-1]["question_ids"], [])

    def test_missing_qa_runner_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"QUESTION_ID": str(index), "ANSWERABLE": "Y"} for index in range(16)]
            splits = root / "splits.json"
            splits.write_text(json.dumps({
                "stage": "protocol", "seeds": [42], "splits": generate(rows, [42], BUDGETS)
            }), encoding="utf-8")
            protocol = root / "protocol.json"
            protocol.write_text(json.dumps({
                "team_approved": True,
                "splits_sha256": file_hash(splits),
                "assignments": [
                    {"model": "bert", "condition": "dapt", "seed": 42, "requested_budget": 16,
                     "owner": "member2"},
                ],
            }), encoding="utf-8")
            runs = root / "runs"
            result = subprocess.run(
                [sys.executable, "-m", "experiments.data_scarcity.run_qa",
                 "--protocol", str(protocol), "--splits", str(splits), "--output", str(runs),
                 "--model", "bert", "--condition", "dapt", "--seed", "42", "--budget", "16",
                 "--run-id", "missing-runner", "--checkpoint", "example",
                 "--runner", str(root / "missing-executable")],
                cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            )
            run = runs / "missing-runner"
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Unable to launch", (run / "runner.log").read_text(encoding="utf-8"))
            execution = json.loads((run / "execution.json").read_text(encoding="utf-8"))
            self.assertEqual(execution["exit_code"], 127)
            self.assertEqual(execution["missing_artifacts"], ["predictions.jsonl", "metrics.json"])
