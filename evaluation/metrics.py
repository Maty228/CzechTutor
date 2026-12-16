from collections import Counter
from statistics import mean, median
from typing import Any

from pydantic import validate_email


def safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0

def calculate_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate lexical detection using exact surface-text matching."""
    tp = fp = fn = 0
    errors = 0
    negative_cases = 0
    negative_false_positives = 0
    successful_latencies = []
    case_results = []

    for prediction in predictions:
        gold = Counter(span["text"] for span in prediction["expected_spans"])

        error = prediction["error"]
        predicted = (
            Counter(span["text"] for span in prediction["predicted_spans"])
            if error is None
            else Counter()
        )

        matches = gold & predicted

        case_tp = sum(matches.values())
        case_fp = sum((predicted - gold).values())
        case_fn = sum((gold - predicted).values())

        tp += case_tp
        fp += case_fp
        fn += case_fn

        if error is not None:
            errors += 1
        else:
            successful_latencies.append(prediction["latency_ms"])

            if not gold:
                negative_cases += 1
                if predicted:
                    negative_false_positives += 1

        case_results.append({
            "id": prediction["id"],
            "category": prediction["category"],
            "tp": case_tp,
            "fp": case_fp,
            "fn": case_fn,
            "error": error,
        })

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2 * tp, 2 * tp + fp + fn)

    return {
        "metric_definition": "Exact surface-text micro matching",
        "total_cases": len(predictions),
        "successful_cases": len(predictions) - errors,
        "failed_cases": errors,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "negative_case_false_positive_rate": (round(negative_false_positives / negative_cases, 4) if negative_cases else None),
        "mean_latency_ms": (round(mean(successful_latencies), 1) if successful_latencies else None),
        "median_latency_ms": (round(median(successful_latencies), 1) if successful_latencies else None),
        "case_results": case_results,
    }


def agreement(correct: int, total: int) -> dict[str, Any]:
    return {
        "correct": correct,
        "total": total,
        "accuracy": (round(correct / total, 4) if total else None),
    }

def calculate_annotation_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    known_correct = 0
    known_total = 0

    ambiguous_correct = 0
    ambiguous_total = 0

    equivalent_correct = 0
    matched_total = 0
    skipped_matches = 0

    for prediction in predictions:
        if prediction["error"] is not None:
            continue

        gold = prediction["expected_spans"]
        predicted = prediction["predicted_spans"]

        shared_texts = ({span["text"] for span in gold} & {span["text"] for span in predicted})

        for text in shared_texts:
            gold_matches = [span for span in gold if span["text"] == text]

            predicted_matches = [span for span in predicted if span["text"] == text]

            # Without character offsets, repeated expressions cannot always be aligned unambiguously
            if (len(gold_matches) != 1 or len(predicted_matches) != 1):
                skipped_matches += min(len(gold_matches), len(predicted_matches))
                continue

            expected = gold_matches[0]
            actual = predicted_matches[0]

            matched_total += 1

            if expected["language"] is None:
                ambiguous_total += 1

                if actual["candidate_language"] is None:
                    ambiguous_correct += 1
            else:
                known_total += 1

                if (actual["candidate_language"] == expected["language"]):
                    known_correct += 1

            if (actual["czech_equivalent"] in expected["equivalents"]):
                equivalent_correct += 1

    return {
        "matched_expressions": matched_total,
        "skipped_unaligned_matches": skipped_matches,
        "known_language": agreement(known_correct, known_total),
        "ambiguous_language": agreement(ambiguous_correct, ambiguous_total),
        "overall_language": agreement(known_correct + ambiguous_correct, known_total + ambiguous_total),
        "czech_equivalent_exact": agreement(equivalent_correct, matched_total),
    }

def calculate_category_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {}

    for prediction in predictions:
        category = prediction["category"]

        groups.setdefault(category, []).append(prediction)

    results = {}

    for category, records in sorted(groups.items()):
        metrics = calculate_metrics(records)
        results[category] = {
            key: value
            for key, value in metrics.items()
            if key != "case_results"
        }

        # F1 is not informative in categories containing no gold substitutions and no predictions

        if metrics["tp"] + metrics["fp"] + metrics["fn"] == 0:
            results[category]["precision"] = None
            results[category]["recall"] = None
            results[category]["f1"] = None
    return results

def calculate_detailed_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = calculate_metrics(predictions)

    metrics["metrics_version"] = "v2"

    metrics["annotations"] = calculate_annotation_metrics(predictions)

    metrics["categories"] = calculate_category_metrics(predictions)

    metrics["failure_rate"] = (round(metrics["failed_cases"] / metrics["total_cases"], 4) if metrics["total_cases"] else None)

    return metrics