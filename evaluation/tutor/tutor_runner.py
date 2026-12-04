
import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

from czechtutor.adapters.llm.openai_compatible import (
    OpenAICompatibleProvider,
)
from czechtutor.bootstrap import load_prompt, prompt_metadata
from czechtutor.config import Settings
from czechtutor.domain.models import (
    DetectionResult,
    LexicalSubstitution,
    Message,
)
from czechtutor.services.tutor import LLMTutor

from evaluation.experiment import ExperimentRun


def load_scenarios(path: Path) -> list[dict]:
    cases = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))

    if not cases:
        raise ValueError("Tutor dataset is empty.")

    # Check required fields and model construction before API calls.
    ids = set()

    for case in cases:
        case_id = case["id"]

        if case_id in ids:
            raise ValueError(f"Duplicate case ID: {case_id}")

        ids.add(case_id)

        for field in ("category", "utterance", "expectation"):
            if not isinstance(case[field], str) or not case[field].strip():
                raise ValueError(f"{case_id}: invalid {field}")

        build_inputs(case)

    return cases


def build_inputs(case: dict):
    history = [
        Message(**message)
        for message in case["history"]
    ]

    detection = DetectionResult(
        spans=tuple(
            LexicalSubstitution(**span)
            for span in case["detection"]["spans"]
        )
    )

    return history, detection


def run_tutor(
    cases: list[dict],
    tutor: LLMTutor,
    experiment: ExperimentRun,
) -> list[dict]:
    results = []

    for index, case in enumerate(cases, start=1):
        history, detection = build_inputs(case)

        record = {
            **case,
            "reply": None,
            "effective_instructions": None,
            "latency_ms": None,
            "error": None,
        }

        started = time.perf_counter()

        try:
            output = tutor.generate_reply(
                utterance=case["utterance"],
                detection=detection,
                history=history,
            )

            record["reply"] = output.reply
            record["effective_instructions"] = (
                output.effective_instructions
            )

        except Exception as error:
            record["error"] = (
                f"{type(error).__name__}: {error}"
            )
            record["effective_instructions"] = getattr(
                error, "effective_instructions", None
            )

        finally:
            record["latency_ms"] = round(
                (time.perf_counter() - started) * 1000,
                1,
            )

        experiment.record(record)
        results.append(record)

        status = "ERROR" if record["error"] else "OK"
        print(f"[{index}/{len(cases)}] {case['id']}: {status}")

    return results


def print_comparison(
    cases: list[dict],
    model_results: dict,
) -> None:
    for case in cases:
        print("\n" + "=" * 70)
        print(f"{case['id']} | {case['category']}")

        for message in case["history"]:
            print(f"{message['role']}: {message['content']}")

        print(f"\nStudent: {case['utterance']}")
        print(f"Expected behavior: {case['expectation']}")

        for model, results in model_results.items():
            result = results[case["id"]]

            print(f"\n--- {model} ---")

            if result["error"]:
                print(result["error"])
            else:
                print(result["reply"])

            print(f"Latency: {result['latency_ms']} ms")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--models",
        nargs="+",
        default=["mini", "mistral-medium-3.5"],
    )
    parser.add_argument("--tutor", default="v3")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "evaluation/datasets/tutor_smoke_v1.jsonl"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    cases = load_scenarios(args.dataset)
    instructions = load_prompt("tutor", args.tutor)

    dataset_hash = hashlib.sha256(
        args.dataset.read_bytes()
    ).hexdigest()

    if args.dry_run:
        print(f"Loaded {len(cases)} scenarios.")
        print(f"Models: {args.models}")
        print("Validation OK. No API calls.")
        return

    settings = Settings.from_env()
    model_results = {}

    for model in args.models:
        print(f"\nRunning model: {model}")

        model_settings = replace(settings, model=model)

        provider = OpenAICompatibleProvider(model_settings)
        tutor = LLMTutor(provider, instructions)

        experiment = ExperimentRun(
            root=Path("logs/experiments/tutor"),
            manifest={
                "experiment_type": "tutor",
                "model": model,
                "provider_url": settings.base_url,
                "dataset": str(args.dataset),
                "dataset_sha256": dataset_hash,
                "dataset_size": len(cases),
                "detection_source": "gold_annotations",
                "tutor_prompt": prompt_metadata(
                    instructions,
                    args.tutor,
                ),
                "generation_parameters": "provider defaults",
            },
        )

        try:
            results = run_tutor(cases, tutor, experiment)

            errors = sum(
                result["error"] is not None
                for result in results
            )

            experiment.finish(
                status=(
                    "completed_with_errors"
                    if errors else "completed"
                ),
                metrics={
                    "total_cases": len(results),
                    "failed_cases": errors,
                },
            )

        except KeyboardInterrupt:
            experiment.finish(status="interrupted")
            raise

        except Exception as error:
            experiment.finish(
                status="failed",
                error=str(error),
            )
            raise

        model_results[model] = {
            result["id"]: result
            for result in results
        }

        print(f"Saved to: {experiment.directory}")

    print_comparison(cases, model_results)


if __name__ == "__main__":
    main()
