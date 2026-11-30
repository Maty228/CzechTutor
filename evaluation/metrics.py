from collections import Counter
from statistics import mean, median
from typing import Any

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




