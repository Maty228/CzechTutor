
import json
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path


RUBRIC_VERSION = "v1"

CRITERIA = {
    "grammar": (
        "Grammatical correctness",
        "Correct grammar, vocabulary and spelling.",
    ),
    "naturalness": (
        "Naturalness",
        "Idiomatic Czech that sounds natural in conversation.",
    ),
    "context": (
        "Context consistency",
        "Relevant response without contradicting known information.",
    ),
    "pedagogy": (
        "Pedagogical quality",
        "Appropriate vocabulary feedback, explanations and restraint.",
    ),
    "initiative": (
        "Conversation initiative",
        "Appropriate continuation, topic transition or closure.",
    ),
}

ERROR_TAGS = [
    "Grammatical error",
    "Incorrect vocabulary",
    "Unnatural Czech",
    "Missing lexical recast",
    "Incorrect lexical recast",
    "Unnecessary correction",
    "Ignored context",
    "Unsupported assumption",
    "Repetitive response",
    "Inappropriate follow-up",
    "Excessive verbosity",
    "Wrong response language",
    "Formatting artifact",
]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def write_atomic(path: Path, content: str) -> None:
    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        content,
        encoding="utf-8",
    )

    temporary.replace(path)


def discover_runs(
    root: Path,
) -> tuple[dict, list[str]]:
    """Discover completed tutor experiments."""
    runs = {}
    warnings = []

    for manifest_path in sorted(
        root.rglob("manifest.json")
    ):
        try:
            manifest = read_json(manifest_path)

            if "tutor_prompt" not in manifest:
                continue

            if manifest["status"] not in (
                "completed",
                "completed_with_errors",
            ):
                continue

            directory = manifest_path.parent
            rows = read_jsonl(
                directory / "predictions.jsonl"
            )

            if len(rows) != manifest["dataset_size"]:
                raise ValueError(
                    "Incomplete prediction file."
                )

            valid = [
                row for row in rows
                if not row.get("error")
                and isinstance(row.get("reply"), str)
                and row["reply"].strip()
            ]

            run_key = str(directory.relative_to(root))

            runs[run_key] = {
                "run_id": manifest["run_id"],
                "model": manifest["model"],
                "prompt_version": (
                    manifest["tutor_prompt"]["version"]
                ),
                "prompt_hash": (
                    manifest["tutor_prompt"]["hash"]
                ),
                "dataset": Path(
                    manifest["dataset"]
                ).stem,
                "dataset_hash": (
                    manifest["dataset_sha256"]
                ),
                "total_cases": len(rows),
                "failed_cases": len(rows) - len(valid),
                "responses": valid,
            }

        except (ValueError, KeyError, OSError) as error:
            warnings.append(
                f"{manifest_path}: {error}"
            )

    return runs, warnings


def create_session(
    root: Path,
    evaluator: str,
    selected_runs: dict,
) -> Path:
    """Create a persistent randomized evaluation queue."""
    items = []
    run_metadata = {}

    for run_key, run in selected_runs.items():
        run_metadata[run_key] = {
            key: value
            for key, value in run.items()
            if key != "responses"
        }

        for response in run["responses"]:
            items.append({
                "item_id": uuid.uuid4().hex,
                "run_key": run_key,
                "case_id": response["id"],
                "category": response["category"],
                "history": response["history"],
                "utterance": response["utterance"],
                "detection": response["detection"],
                "expectation": response["expectation"],
                "reply": response["reply"],
            })

    if not items:
        raise ValueError(
            "No valid responses to evaluate."
        )

    random.SystemRandom().shuffle(items)

    now = datetime.now(timezone.utc)

    evaluation_id = (
        f"evaluation_{now:%Y%m%dT%H%M%SZ}_"
        f"{uuid.uuid4().hex[:8]}"
    )

    directory = root / evaluation_id

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    manifest = {
        "evaluation_id": evaluation_id,
        "evaluator": evaluator,
        "created_at": now.isoformat(),
        "rubric_version": RUBRIC_VERSION,
        "runs": run_metadata,
        "items": items,
    }

    write_atomic(
        directory / "manifest.json",
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
    )

    write_atomic(
        directory / "ratings.jsonl",
        "",
    )

    return directory


def load_ratings(directory: Path) -> dict:
    """Return one rating per evaluation item."""
    return {
        rating["item_id"]: rating
        for rating in read_jsonl(
            directory / "ratings.jsonl"
        )
    }


def save_rating(
    directory: Path,
    item_id: str,
    scores: dict,
    flags: list[str],
    notes: str,
) -> None:
    """Create or update a rating atomically."""
    manifest = read_json(
        directory / "manifest.json"
    )

    valid_ids = {
        item["item_id"]
        for item in manifest["items"]
    }

    if item_id not in valid_ids:
        raise ValueError("Unknown evaluation item.")

    if set(scores) != set(CRITERIA):
        raise ValueError("Incomplete rating.")

    for criterion, value in scores.items():
        if criterion == "pedagogy" and value is None:
            continue

        if type(value) is not int or value not in range(1, 6):
            raise ValueError(
                f"Invalid score for {criterion}."
            )

    if not set(flags).issubset(ERROR_TAGS):
        raise ValueError("Unknown error tag.")

    ratings = load_ratings(directory)

    ratings[item_id] = {
        "item_id": item_id,
        "scores": scores,
        "flags": flags,
        "notes": notes.strip(),
        "rated_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    content = "".join(
        json.dumps(
            rating,
            ensure_ascii=False,
        ) + "\n"
        for rating in ratings.values()
    )

    write_atomic(
        directory / "ratings.jsonl",
        content,
    )
