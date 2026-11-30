import argparse
import hashlib
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from czechtutor.adapters.llm.openai_compatible import (
    OpenAICompatibleProvider
)
from czechtutor.bootstrap import load_prompt, prompt_metadata
from czechtutor.config import Settings
from czechtutor.domain.ports import LexicalDetector
from czechtutor.services.detector import LLMLexicalDetector

from evaluation.dataset import DatasetCase, load_dataset
from evaluation.experiment import ExperimentRun, utc_now
from evaluation.metrics import calculate_metrics


def run_dataset(cases: list[DatasetCase], detector: LexicalDetector, experiment: ExperimentRun) -> list[dict[str, Any]]:
    """Evaluate one detector on every dataset case."""
    predictions = []

    for index, case in enumerate(cases, start=1):
        record = {
            "id": case.id,
            "category": case.category,
            "utterance": case.utterance,
            "expected_spans": [asdict(span) for span in case.expected_spans],
            "predicted_spans": [],
            "raw_detection_output": None,
            "error": None,
            "latency_ms": None,
            "timestamp": utc_now(),
        }
        started = time.perf_counter()

        try:
            detection_run = detector.detect(case.utterance)

            record["raw_detection_output"] = detection_run.raw_output
            record["predicted_spans"] = [asdict(span) for span in detection_run.result.spans]

        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"

            # Preserve malformed LLM output when available.
            record["raw_detection_output"] = getattr(error, "raw_output", None)

        finally:
            record["latency_ms"] = round((time.perf_counter() - started) * 1000, 1,)

        experiment.record(record)
        predictions.append(record)

        status = "ERROR" if record["error"] else "OK"
        print(f"[{index}/{len(cases)}] {case.id}: {status}")
    return predictions



def evaluate_model(
    settings: Settings,
    cases: list[DatasetCase],
    instructions: str,
    detector_version: str,
    dataset_path: Path,
    dataset_hash: str,
    output_directory: Path,
) -> dict[str, Any]:
    provider = OpenAICompatibleProvider(settings)

    detector = LLMLexicalDetector(
        llm=provider,
        instructions=instructions,
    )

    experiment = ExperimentRun(
        root=output_directory,
        manifest={
            "experiment_type": "detector",
            "dataset": str(dataset_path),
            "dataset_sha256": dataset_hash,
            "dataset_size": len(cases),
            "model": settings.model,
            "provider_url": settings.base_url,
            "detector_prompt": prompt_metadata(
                instructions,
                detector_version,
            ),
            "generation_parameters": "provider defaults",
        },
    )

    print(f"\nRunning model: {settings.model}")
    print(f"Experiment: {experiment.directory}")

    try:
        predictions = run_dataset(
            cases,
            detector,
            experiment,
        )

        metrics = calculate_metrics(predictions)

        status = (
            "completed_with_errors"
            if metrics["failed_cases"]
            else "completed"
        )

        experiment.finish(status, metrics)

    except KeyboardInterrupt:
        experiment.finish("interrupted")
        raise

    except Exception as error:
        experiment.finish(
            "failed",
            error=f"{type(error).__name__}: {error}",
        )
        raise

    print(f"F1: {metrics['f1']:.3f}")
    print(f"Saved to: {experiment.directory}")

    return {
        "model": settings.model,
        "directory": str(experiment.directory),
        **metrics,
    }


def print_comparison(results: list[dict[str, Any]]) -> None:
    print("\n" + "=" * 90)
    print("DETECTOR MODEL COMPARISON")
    print("=" * 90)

    print(
        f"{'Model':<26}"
        f"{'Precision':>11}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'Latency':>13}"
        f"{'Errors':>8}"
    )

    print("-" * 90)

    for result in sorted(
        results,
        key=lambda item: item["f1"],
        reverse=True,
    ):
        latency = result["mean_latency_ms"]

        latency_text = (
            f"{latency:.0f} ms"
            if latency is not None
            else "N/A"
        )

        print(
            f"{result['model']:<26}"
            f"{result['precision']:>11.3f}"
            f"{result['recall']:>10.3f}"
            f"{result['f1']:>10.3f}"
            f"{latency_text:>13}"
            f"{result['failed_cases']:>8}"
        )




def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate CzechTutor lexical detection."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(
            "evaluation/datasets/lexical_smoke_v1.jsonl"
        ),
    )

    model_group = parser.add_mutually_exclusive_group()

    model_group.add_argument(
        "--model",
        type=str,
        default=None,
    )

    model_group.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Evaluate multiple models sequentially.",
    )

    parser.add_argument(
        "--detector",
        default="v2",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/experiments"),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    cases = load_dataset(args.dataset)
    instructions = load_prompt("detector", args.detector)

    dataset_hash = hashlib.sha256(
        args.dataset.read_bytes()
    ).hexdigest()

    models = args.models

    if args.model is not None:
        models = [args.model]

    if models is not None:
        models = list(dict.fromkeys(models))

    if args.dry_run:
        print(f"Dataset: {args.dataset}")
        print(f"Examples: {len(cases)}")
        print(f"Dataset SHA-256: {dataset_hash}")
        print(f"Detector: {args.detector}")
        print(f"Models: {models or 'Environment default'}")
        print("Validation OK. No API requests sent.")
        return

    settings = Settings.from_env()

    if models is None:
        models = [settings.model]

    results = []

    try:
        for index, model in enumerate(models, start=1):
            print(f"\nModel {index}/{len(models)}")

            model_settings = replace(
                settings,
                model=model,
            )

            result = evaluate_model(
                settings=model_settings,
                cases=cases,
                instructions=instructions,
                detector_version=args.detector,
                dataset_path=args.dataset,
                dataset_hash=dataset_hash,
                output_directory=args.output,
            )

            results.append(result)

    except KeyboardInterrupt:
        print("\nEvaluation interrupted. Results preserved.")

    if results:
        print_comparison(results)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()