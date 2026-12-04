import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import re

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON using an atomic file replacement."""
    temporary = path.with_suffix(path.suffix + ".tmp")

    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)

class ExperimentRun:
    """Owns the files and lifecycle of one evaluation run."""

    def __init__(self, root: Path, manifest: dict[str, Any]) -> None:
        date = datetime.now().astimezone().date().isoformat()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

        model = manifest.get("model", "unknown")

        prompt = (
                manifest.get("detector_prompt")
                or manifest.get("tutor_prompt")
                or {}
        )

        version = prompt.get("version", "unknown")

        dataset = Path(
            manifest.get("dataset", "unknown")
        ).stem

        # Ensure all components are filesystem-safe.
        model = re.sub(r"[^a-zA-Z0-9._-]", "_", model)
        version = re.sub(r"[^a-zA-Z0-9._-]", "_", version)
        dataset = re.sub(r"[^a-zA-Z0-9._-]", "_", dataset)

        run_id = (
            f"run_{model}_{version}_{dataset}_{timestamp}"
        )

        self.directory = root / date / run_id
        self.directory.mkdir(parents=True, exist_ok=True)

        self.predictions_path = (self.directory / ("predictions.jsonl"))

        self.manifest_path = (self.directory / "manifest.json")
        self.metrics_path = (self.directory / "metrics.json")

        self.manifest = {
            **manifest,
            "run_id": run_id,
            "started_at": utc_now(),
            "finished_at": None,
            "status": "running",
        }

        self.predictions_path.touch()
        write_json(self.manifest_path, self.manifest)

    def record(self, prediction: dict[str, Any]) -> None:
        """Append one prediction without rewriting earlier rows."""
        line = json.dumps(prediction, ensure_ascii=False) + "\n"

        with self.predictions_path.open("a", encoding="utf-8") as file:
            file.write(line)
            file.flush()
            os.fsync(file.fileno())

    def finish(self, status: str, metrics: dict[str, Any] | None = None, error: str | None = None) -> None:
        if metrics is not None:
            write_json(self.metrics_path, metrics)

        self.manifest["status"] = status
        self.manifest["finished_at"] = utc_now()

        if error is not None:
            self.manifest["error"] = error

        write_json(self.manifest_path, self.manifest)






