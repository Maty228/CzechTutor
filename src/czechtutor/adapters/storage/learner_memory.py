from czechtutor.domain.learner import LearnerProfile

class InMemoryLearnerStore:
    """In-memory storage of learner profiles."""

    def __init__(self) -> None:
        self._profiles: dict[str, LearnerProfile] = {}

    def get(self, learner_id: str) -> LearnerProfile | None:
        return self._profiles.get(learner_id)

    def save(self, learner_id: str, profile: LearnerProfile) -> None:
        self._profiles[learner_id] = profile