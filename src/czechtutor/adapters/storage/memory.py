from threading import Lock

from czechtutor.domain.models import Message

class InMemoryConversationStore:
    """Thread-safe in-memory conversation storage."""

    def __init__(self) -> None:
        self._histories: dict[str, list[Message]] = {}
        self._lock = Lock()

    def get_history(self, session_id: str) -> list[Message]:
        with self._lock:
            return list(self._histories.get(session_id, []))

    def append_turn(
            self,
            session_id: str,
            utterance: str,
            reply: str,
    ) -> None:
        with self._lock:
            history = self._histories.setdefault(session_id, [])

            history.extend([
                Message(role="user", content=utterance),
                Message(role="assistant", content=reply),
            ])