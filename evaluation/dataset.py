import json
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ExpectedSpan:
    text: str
    language: str | None
    equivalents: tuple[str, ...]

@dataclass(frozen=True)
class DatasetCase:
    id: str
    category: str
    utterance: str
    expected_spans: tuple[ExpectedSpan, ...]

def load_dataset(path: Path) -> list[DatasetCase]:
    """Load and validate a JSONL lexical-detection dataset."""
    cases = []
    seen_ids = set()

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError(f"Expected a JSON object.")

                case_id = data["id"]
                category = data["category"]
                utterance = data["utterance"]
                raw_spans = data["expected_spans"]

                for name, value in (
                    ("id", case_id),
                    ("category", category),
                    ("utterance", utterance),
                ):
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"Invalid {name}.")
                if case_id in seen_ids:
                    raise ValueError(f"Duplicate ID: {case_id}.")

                if not isinstance(raw_spans, list):
                    raise ValueError(f"expected_spans must be a list.")

                spans = []

                for raw in raw_spans:
                    if not isinstance(raw, dict):
                        raise ValueError("Invalid expected span.")

                    text = raw["text"]
                    language = raw["language"]
                    equivalents = raw["equivalents"]

                    if not isinstance(text, str) or not text:
                        raise ValueError("Invalid span text.")

                    if text not in utterance:
                        raise ValueError(f"Span {text!r} is not in utterance.")

                    if language is not None and not isinstance(language, str):
                        raise ValueError("Invalid language.")

                    if (not isinstance(equivalents, list) or not equivalents or
                            not all(isinstance(item, str) and item.strip() for item in equivalents)):
                        raise ValueError("Invalid equivalents.")

                    spans.append(ExpectedSpan(text=text, language=language, equivalents=tuple(equivalents)))

                cases.append(DatasetCase(id=case_id, category=category, utterance=utterance, expected_spans=tuple(spans)))

                seen_ids.add(case_id)

            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error

    if not cases:
        raise ValueError(f"Dataset is empty: {path}")
    return cases