import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from czechtutor.domain.learner import LearnerProfile
from czechtutor.services.learner_context import LEARNER_CONTEXT_VERSION
from czechtutor.domain.models import ChatResult
from czechtutor.domain.ports import (
    ConversationStore,
    LearnerStore,
    LexicalDetector,
    SessionLogger,
    Tutor
)


def create_session_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{uuid.uuid4().hex[:6]}"

def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")

class ConversationService:
    def __init__(
            self,
            detector: LexicalDetector,
            tutor: Tutor,
            store: ConversationStore,
            logger: SessionLogger,
            learner_store: LearnerStore,
    ) -> None:
        self.detector = detector
        self.tutor = tutor
        self.store = store
        self.logger = logger

        self.learner_store = learner_store
        self._session_profiles: dict[str, LearnerProfile | None] = {}

    def start_session(self, metadata: dict[str, Any], *, learner_id: str | None = None) -> str:
        profile = self.get_learner_profile(learner_id) if learner_id is not None else None

        session_id = create_session_id()
        session_metadata = {
            **metadata,
            "learner_id": learner_id,
            "learner_profile": (
                asdict(profile)
                if profile is not None
                else None
            ),
            "learner_context_version": (
                LEARNER_CONTEXT_VERSION
                if profile is not None
                   and profile != LearnerProfile()
                else None
            ),
        }
        self.logger.start(session_id, session_metadata)
        self._session_profiles[session_id] = profile
        return session_id

    def end_session(self, session_id: str) -> None:
        if session_id not in self._session_profiles:
            raise KeyError(f"Unknown or closed session: {session_id}")

        self.logger.finish(session_id)
        del self._session_profiles[session_id]

    def chat(self, session_id: str, utterance: str) -> ChatResult:
        if session_id not in self._session_profiles:
            raise KeyError(f"Unknown or closed session: {session_id}")

        profile = self._session_profiles[session_id]
        if not utterance.strip():
            raise ValueError("Utterance must not be empty.")

        history = self.store.get_history(session_id)

        turn = {
            "timestamp": now(),
            "learner_utterance": utterance,
            "raw_detection_output": None,
            "detection": None,
            "detection_error": None,
            "detection_latency_ms": None,
            "effective_tutor_instructions": None,
            "tutor_reply": None,
            "tutor_error": None,
            "tutor_latency_ms": None,
        }

        detection = None

        try:
            # Step 1: Lexical analysis
            started = time.perf_counter()

            try:
                run = self.detector.detect(utterance, profile=profile)

                detection = run.result
                turn["raw_detection_output"] = run.raw_output
                turn["detection"] = asdict(detection)
            except Exception as error:
                turn["detection_error"] = (
                    f"{type(error).__name__}: {error}"
                )
                turn["raw_detection_output"] = getattr(
                    error, "raw_output", None
                )
            finally:
                turn["detection_latency_ms"] = round(
                    (time.perf_counter() - started) * 1000,
                    1,
                )

            # Step 2: Tutor response
            started = time.perf_counter()

            try:
                output= self.tutor.generate_reply(
                    utterance=utterance,
                    detection=detection,
                    history=history,
                    profile=profile
                )

                turn["effective_tutor_instructions"] = output.effective_instructions
                turn["tutor_reply"] = output.reply

                self.store.append_turn(
                    session_id=session_id,
                    utterance=utterance,
                    reply=output.reply,
                )

                return ChatResult(reply=output.reply, detection=detection, detection_error=turn["detection_error"])

            except Exception as error:
                turn["tutor_error"] = f"{type(error).__name__}: {error}"
                turn["effective_tutor_instructions"] = getattr(error, "effective_tutor_instructions", None)
                raise


            finally:
                turn["tutor_latency_ms"] = round(
                    (time.perf_counter() - started) * 1000, 1
                )
        finally:
            # Record every attempted turn, including failures.
            self.logger.record(session_id, turn)

    def create_learner(self, profile: LearnerProfile) -> str:
        """Create a new learner and return their id"""
        learner_id = uuid.uuid4().hex

        self.learner_store.save(learner_id, profile)

        return learner_id

    def get_learner_profile(self, learner_id: str) -> LearnerProfile:
        """Retrieve an existing learner profile."""
        profile = self.learner_store.get(learner_id)

        if profile is None:
            raise KeyError(f"Unknown learner: {learner_id}")

        return profile

    def update_learner_profile(self, learner_id: str, profile: LearnerProfile) -> None:
        """Replace an existing learner profile."""

        self.get_learner_profile(learner_id)

        self.learner_store.save(learner_id, profile)