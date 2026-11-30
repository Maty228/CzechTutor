
import argparse
import json
from collections import defaultdict
from pathlib import Path


def compare_runs(root: Path) -> None:
    groups = defaultdict(list)

    for manifest_path in root.glob("*/*/manifest.json"):
        metrics_path = manifest_path.parent / "metrics.json"

        if not metrics_path.exists():
            continue

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        metrics = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        dataset_hash = manifest.get(
            "dataset_sha256", "unknown"
        )

        groups[dataset_hash].append({
            "run_id": manifest["run_id"],
            "model": manifest["model"],
            "prompt": manifest["detector_prompt"]["version"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "errors": metrics["failed_cases"],
        })

    if not groups:
        print("No completed evaluation results found.")
        return

    for dataset_hash, runs in sorted(groups.items()):
        print(f"\nDataset SHA-256: {dataset_hash}")
        print(
            f"{'Model':<24} {'Prompt':<8} "
            f"{'P':>7} {'R':>7} {'F1':>7} {'Errors':>7}"
        )
        print("-" * 70)

        for run in sorted(
            runs, key=lambda item: item["f1"], reverse=True
        ):
            print(
                f"{run['model']:<24} "
                f"{run['prompt']:<8} "
                f"{run['precision']:>7.3f} "
                f"{run['recall']:>7.3f} "
                f"{run['f1']:>7.3f} "
                f"{run['errors']:>7}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("logs/experiments"),
    )

    args = parser.parse_args()
    compare_runs(args.root)
