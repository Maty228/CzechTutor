
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.dataset import load_dataset


class TestDataset(unittest.TestCase):
    def test_load_valid_dataset(self):
        example = {
            "id": "case_001",
            "category": "ukrainian",
            "utterance": "Koupím хліб.",
            "expected_spans": [{
                "text": "хліб",
                "language": "uk",
                "equivalents": ["chléb"],
            }],
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(
                json.dumps(example, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            cases = load_dataset(path)

        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].id, "case_001")
        self.assertEqual(
            cases[0].expected_spans[0].text,
            "хліб",
        )

    def test_rejects_invalid_span(self):
        example = {
            "id": "case_001",
            "category": "ukrainian",
            "utterance": "Ahoj.",
            "expected_spans": [{
                "text": "хліб",
                "language": "uk",
                "equivalents": ["chléb"],
            }],
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_text(
                json.dumps(example, ensure_ascii=False),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
