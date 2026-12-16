from collections.abc import Sequence
from typing import Protocol, Any

from .session import ConversationSession
from .learner import LearnerProfile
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
    def detect(self, utterance: str, *, profile: LearnerProfile | None = None) -> DetectionRun:
        ...


class Tutor(Protocol):
    def generate_reply(
            self,
            utterance: str,
            detection: DetectionResult | None,
            history: Sequence[Message],
            *,
            profile: LearnerProfile | None = None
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

class LearnerStore(Protocol):
    """Storage interface for learner profiles."""

    def get(self, learner_id: str) -> LearnerProfile | None:
        ...

    def save(self, learner_id: str, profile: LearnerProfile) -> None:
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

    def record(self, session_id: str, turn: dict[str, Any]) -> None:
        ...

class SessionStore(Protocol):
    """Storage interface for conversation sessions."""

    def get(self, session_id: str) -> ConversationSession | None:
        ...

    def save(self, session: ConversationSession) -> None:
        ...