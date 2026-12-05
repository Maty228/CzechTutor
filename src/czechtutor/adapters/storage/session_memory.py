from threading import Lock

from czechtutor.domain.session import ConversationSession

class InMemorySessionStore:
    """Thread-safe in-memory storage of sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, ConversationSession] = {}
        self._lock = Lock()

    def get(self, session_id: str) -> ConversationSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def save(self, session: ConversationSession) -> None:
        with self._lock:
            self._sessions[session.id] = session