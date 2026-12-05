from dataclasses import dataclass
from datetime import datetime

from czechtutor.domain.learner import LearnerProfile


@dataclass(frozen=True)
class ConversationSession:
    """Represents a conversation and its learner snapshot."""

    id: str
    learner_id: str | None
    learner_profile: LearnerProfile | None
    created_at: datetime
    ended_at: datetime | None = None

    @property
    def is_active(self) -> bool:
        return self.ended_at is None