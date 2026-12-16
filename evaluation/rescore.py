
import argparse
import json
from pathlib import Path

from evaluation.experiment import write_json
from evaluation.metrics import calculate_detailed_metrics


def rescore_runs(root: Path) -> None:
    for manifest_path in sorted(
        root.rglob("manifest.json")
    ):
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        # Older detector runs have no experiment_type.
        if "detector_prompt" not in manifest:
            continue

        if manifest["status"] not in (
            "completed",
            "completed_with_errors",
        ):
            continue

        directory = manifest_path.parent
        predictions_path = directory / "predictions.jsonl"

        predictions = [
            json.loads(line)
            for line in predictions_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

        if len(predictions) != manifest["dataset_size"]:
            print(f"Skipping incomplete run: {directory}")
            continue

        metrics = calculate_detailed_metrics(predictions)

        write_json(
            directory / "metrics_v2.json",
            metrics,
        )

        print(
            f"{manifest['model']}: "
            f"F1={metrics['f1']:.3f} | "
            f"{directory.name}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("logs/experiments"),
    )

    args = parser.parse_args()
    rescore_runs(args.root)
