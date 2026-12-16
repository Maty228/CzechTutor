
import json
from threading import Lock
from datetime import datetime
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class JsonSessionLogger:
    """Persists experiment sessions as individual JSON files."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = Lock()

    def _path(self, session_id: str) -> Path:
        return self.directory / f"{session_id}.json"

    def _save(self, session_id: str) -> None:
        session = self._sessions[session_id]
        path = self._path(session_id)

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(session, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)

    def start(self, session_id: str, metadata: dict[str, Any],) -> None:
        with self._lock:
            if (
                session_id in self._sessions
                or self._path(session_id).exists()
            ):
                raise ValueError("Session already exists.")

            self._sessions[session_id] = {
                "session_id": session_id,
                "started_at": now(),
                "ended_at": None,
                "learner_id": metadata.get("learner_id"),
                "learner_profile": metadata.get("learner_profile"),
                "learner_context_version": metadata.get(
                    "learner_context_version"
                ),
                "model": metadata["model"],
                "models": metadata.get(
                    "models", {
                        "detector": metadata["model"],
                        "tutor": metadata["model"],
                    }
                ),
                "provider_url": metadata["provider_url"],
                "prompts": metadata["prompts"],
                "turns": [],
            }

            self._save(session_id)

    def record(self, session_id: str, turn: dict[str, Any]) -> None:
        with self._lock:
            self._sessions[session_id]["turns"].append(turn.copy())
            self._save(session_id)

    def finish(self, session_id: str) -> None:
        with self._lock:
            self._sessions[session_id]["ended_at"] = now()
            self._save(session_id)
