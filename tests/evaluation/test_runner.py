
import json
import tempfile
import unittest
from pathlib import Path

from czechtutor.domain.models import (
    DetectionResult,
    DetectionRun,
    LexicalSubstitution,
)
from evaluation.dataset import DatasetCase, ExpectedSpan
from evaluation.experiment import ExperimentRun
from evaluation.metrics import calculate_metrics
from evaluation.runner import run_dataset


class FakeDetector:
    def detect(self, utterance: str) -> DetectionRun:
        if "молоко" in utterance:
            result = DetectionResult(
                spans=(
                    LexicalSubstitution(
                        text="молоко",
                        candidate_language=None,
                        czech_equivalent="mléko",
                    ),
                )
            )
            raw = (
                '{"spans":[{"text":"молоко",'
                '"candidate_language":null,'
                '"czech_equivalent":"mléko"}]}'
            )
        else:
            result = DetectionResult()
            raw = '{"spans":[]}'

        return DetectionRun(
            result=result,
            raw_output=raw,
        )


class TestExperimentRunner(unittest.TestCase):
    def test_run_writes_predictions_and_metrics(self):
        cases = [
            DatasetCase(
                id="case_1",
                category="positive",
                utterance="Potřebuju молоко.",
                expected_spans=(
                    ExpectedSpan(
                        text="молоко",
                        language=None,
                        equivalents=("mléko",),
                    ),
                ),
            ),
            DatasetCase(
                id="case_2",
                category="negative",
                utterance="Dnes jdu do školy.",
                expected_spans=(),
            ),
        ]

        with tempfile.TemporaryDirectory() as directory:
            run = ExperimentRun(
                root=Path(directory),
                manifest={
                    "dataset": "test",
                    "model": "fake-model",
                },
            )

            predictions = run_dataset(
                cases=cases,
                detector=FakeDetector(),
                experiment=run,
            )

            metrics = calculate_metrics(predictions)
            run.finish(status="completed", metrics=metrics)

            rows = [
                json.loads(line)
                for line in run.predictions_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]

            saved_metrics = json.loads(
                run.metrics_path.read_text(encoding="utf-8")
            )

            saved_manifest = json.loads(
                run.manifest_path.read_text(encoding="utf-8")
            )

        self.assertEqual(len(rows), 2)
        self.assertEqual(saved_metrics["f1"], 1.0)
        self.assertEqual(
            saved_manifest["status"],
            "completed",
        )


if __name__ == "__main__":
    unittest.main()
