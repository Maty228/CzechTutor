
import unittest

from evaluation.metrics import calculate_metrics, calculate_annotation_metrics


class TestMetrics(unittest.TestCase):
    def test_precision_recall_and_errors(self):
        predictions = [
            {
                "id": "case_1",
                "category": "positive",
                "expected_spans": [{"text": "молоко"}],
                "predicted_spans": [{"text": "молоко"}],
                "error": None,
                "latency_ms": 100.0,
            },
            {
                "id": "case_2",
                "category": "negative",
                "expected_spans": [],
                "predicted_spans": [{"text": "staci"}],
                "error": None,
                "latency_ms": 200.0,
            },
            {
                "id": "case_3",
                "category": "positive",
                "expected_spans": [{"text": "хліб"}],
                "predicted_spans": [],
                "error": "Invalid JSON",
                "latency_ms": 300.0,
            },
        ]

        metrics = calculate_metrics(predictions)

        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 1)
        self.assertEqual(metrics["fn"], 1)

        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)

        self.assertEqual(metrics["failed_cases"], 1)
        self.assertEqual(
            metrics["negative_case_false_positive_rate"],
            1.0,
        )

    def test_annotation_agreement(self):
        predictions = [
            {
                "id": "test_001",
                "error": None,
                "expected_spans": [
                    {
                        "text": "ключ",
                        "language": None,
                        "equivalents": ["klíč"],
                    },
                    {
                        "text": "réunion",
                        "language": "fr",
                        "equivalents": [
                            "schůzka",
                            "setkání",
                        ],
                    },
                ],
                "predicted_spans": [
                    {
                        "text": "ключ",
                        "candidate_language": "ru",
                        "czech_equivalent": "klíč",
                    },
                    {
                        "text": "réunion",
                        "candidate_language": "fr",
                        "czech_equivalent": "setkání",
                    },
                ],
            }
        ]

        metrics = calculate_annotation_metrics(predictions)

        self.assertEqual(metrics["matched_expressions"], 2)

        self.assertEqual(
            metrics["known_language"]["accuracy"], 1.0
        )

        self.assertEqual(
            metrics["ambiguous_language"]["accuracy"], 0.0
        )

        self.assertEqual(
            metrics["overall_language"]["accuracy"], 0.5
        )

        self.assertEqual(
            metrics["czech_equivalent_exact"]["accuracy"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
