import unittest

import torch

from src.evaluation.techqa_reader import best_windows, select_threshold
from src.training.techqa_reader import token_labels


class TechQAReaderTests(unittest.TestCase):
    def test_best_span_respects_context_and_length(self):
        feature = ("doc", "Fix pack.", {}, [None, None, (0, 3), (4, 8), (8, 9), None], 0)
        start = torch.tensor([[1.0, 999.0, 4.0, 0.5, 0.0, 999.0]])
        end = torch.tensor([[1.0, 999.0, 0.0, 5.0, 8.0, 999.0]])
        prediction, = best_windows(start, end, [feature], 2)
        self.assertEqual(prediction["answer"], "Fix pack")
        self.assertEqual(prediction["score"], 7.0)

    def test_token_labels_requires_the_full_answer(self):
        self.assertEqual(token_labels([None, (1, 3), (4, 6)], 2, 6), (1, 2))
        self.assertIsNone(token_labels([None, (1, 3), (4, 6)], 2, 7))

    def test_tuning_chooses_a_threshold_that_accepts_only_the_answerable_span(self):
        gold = {
            "yes": {"ANSWERABLE": "Y", "DOCUMENT": "a", "ANSWER": "pack", "START_OFFSET": 0, "END_OFFSET": 4},
            "no": {"ANSWERABLE": "N"},
        }
        predictions = [
            {"question_id": "yes", "answer": "pack", "doc_id": "a", "score": 2.0,
             "start_offset": 0, "end_offset": 4},
            {"question_id": "no", "answer": "wrong", "score": 0.5},
        ]
        self.assertEqual(select_threshold(gold, predictions), (2.0, 1.0))
