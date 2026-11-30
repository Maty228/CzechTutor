from czechtutor.domain.models import Message

class InMemoryConversationStore:
    """Stores message histories in memory, per session."""

    def __init__(self) -> None:
        self._histories: dict[str, list[Message]] = {}

    def get_history(self, session_id: str) -> list[Message]:
        return list(self._histories.get(session_id, []))

    def append_turn(
            self,
            session_id: str,
            utterance: str,
            reply: str,
    ) -> None:
        history = self._histories.setdefault(session_id, [])

        history.extend([
            Message(role="user", content=utterance),
            Message(role="assistant", content=reply),
        ])