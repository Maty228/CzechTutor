
import unittest

from evaluation.metrics import calculate_metrics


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


if __name__ == "__main__":
    unittest.main()
