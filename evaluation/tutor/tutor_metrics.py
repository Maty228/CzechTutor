
from collections import Counter
from statistics import mean

from evaluation.tutor.tutor_rating import CRITERIA


def average(values: list) -> float | None:
    valid = [
        value
        for value in values
        if value is not None
    ]

    return round(mean(valid), 3) if valid else None


def summarize_ratings(
    manifest: dict,
    ratings: dict,
) -> list[dict]:
    """Aggregate ratings separately for each run."""
    summaries = []

    for run_key, run in manifest["runs"].items():
        items = [
            item
            for item in manifest["items"]
            if item["run_key"] == run_key
        ]

        completed = [
            ratings[item["item_id"]]
            for item in items
            if item["item_id"] in ratings
        ]

        dimensions = {}
        sample_counts = {}

        for criterion in CRITERIA:
            values = [
                rating["scores"][criterion]
                for rating in completed
            ]

            dimensions[criterion] = average(values)

            sample_counts[criterion] = sum(
                value is not None
                for value in values
            )

        errors = Counter(
            flag
            for rating in completed
            for flag in rating["flags"]
        )

        summaries.append({
            "model": run["model"],
            "prompt_version": run["prompt_version"],
            "prompt_hash": run["prompt_hash"],
            "dataset": run["dataset"],
            "dataset_hash": run["dataset_hash"],
            "run_id": run["run_id"],
            "rated": len(completed),
            "available": len(items),
            "failed_responses": run["failed_cases"],
            **dimensions,
            "overall": average(
                list(dimensions.values())
            ),
            "sample_counts": sample_counts,
            "errors": dict(errors),
        })

    return summaries
