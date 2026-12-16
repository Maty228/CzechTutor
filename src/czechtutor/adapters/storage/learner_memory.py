from threading import Lock

from czechtutor.domain.learner import LearnerProfile

class InMemoryLearnerStore:
    """Thread-safe in-memory storage of learner profiles."""

    def __init__(self) -> None:
        self._profiles: dict[str, LearnerProfile] = {}
        self._lock = Lock()

    def get(self, learner_id: str) -> LearnerProfile | None:
        with self._lock:
            return self._profiles.get(learner_id)

    def save(self, learner_id: str, profile: LearnerProfile) -> None:
        with self._lock:
            self._profiles[learner_id] = profile