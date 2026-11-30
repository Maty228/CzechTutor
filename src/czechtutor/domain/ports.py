from collections.abc import Sequence
from typing import Protocol, Any

from .models import (
    DetectionResult,
    DetectionRun,
    Message,
    TutorOutput
)


class LLMProvider(Protocol):
    """Interface for text generation using an LLM."""
    def complete(self, messages: Sequence[Message]) -> str:
        """Generate a response from a sequence of chat messages."""
        ...


class LexicalDetector(Protocol):
    def detect(self, utterance: str) -> DetectionRun:
        ...


class Tutor(Protocol):
    def generate_reply(
            self,
            utterance: str,
            detection: DetectionResult | None,
            history: Sequence[Message]
    ) -> TutorOutput:
        ...


class ConversationStore(Protocol):
    """Stores conversation history."""
    def get_history(self, session_id: str) -> list[Message]:
        ...

    def append_turn(
            self,
            session_id: str,
            utterance: str,
            reply: str,
    ) -> None:
        ...

class SessionLogger(Protocol):
    """Records experiment sessions and individual turns."""

    def start(
            self,
            session_id: str,
            metadata: dict[str, Any]
    ) -> None:
        ...

    def finish(self, session_id: str) -> None:
        ...