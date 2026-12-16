import time
import uuid
from dataclasses import asdict, replace
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any
from threading import Lock

from czechtutor.domain.session import ConversationSession
from czechtutor.domain.errors import (
    LearnerNotFoundError,
    SessionNotFoundError,
    SessionClosedError,
    SessionBusyError,
    InvalidUtteranceError,
)
from czechtutor.domain.learner import LearnerProfile
from czechtutor.services.learner_context import LEARNER_CONTEXT_VERSION
from czechtutor.domain.models import ChatResult, Message
from czechtutor.domain.ports import (
    ConversationStore,
    LearnerStore,
    LexicalDetector,
    SessionLogger,
    Tutor,
    SessionStore
)


def create_session_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{uuid.uuid4().hex}"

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
            session_store: SessionStore,
    ) -> None:
        self.detector = detector
        self.tutor = tutor
        self.store = store
        self.logger = logger
        self.learner_store = learner_store
        self.session_store = session_store

        self._session_locks: dict[str, Lock] = {}
        self._session_locks_guard = Lock()

    def start_session(self, metadata: dict[str, Any], *, learner_id: str | None = None) -> str:
        """Create a session with an immutable learner snapshot."""
        profile = self.get_learner_profile(learner_id) if learner_id is not None else None

        session = ConversationSession(
            id=create_session_id(),
            learner_id=learner_id,
            learner_profile=profile,
            created_at=datetime.now(timezone.utc),
        )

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
        self.logger.start(session.id, session_metadata)
        self.session_store.save(session)
        return session.id

    def get_session(self, session_id: str) -> ConversationSession:
        """Retrieve an existing conversation session."""

        session = self.session_store.get(session_id)

        if session is None:
            raise SessionNotFoundError(f"Unknown session: {session_id}")

        return session

    def get_history(self, session_id: str) -> list[Message]:
        """Return a snapshot of the conversation history."""

        self.get_session(session_id)

        return self.store.get_history(session_id)

    def _get_session_lock(self, session_id: str) -> Lock:
        """Return the shared lock for a session."""

        with self._session_locks_guard:
            if session_id not in self._session_locks:
                self._session_locks[session_id] = Lock()

            return self._session_locks[session_id]

    @contextmanager
    def _session_operation(self, session_id: str) -> Iterator[ConversationSession]:
        """Allow one active operation per session."""

        # Reject unknown sessions before allocating a lock.

        self.get_session(session_id)

        lock = self._get_session_lock(session_id)

        if not lock.acquire(blocking=False):
            raise SessionBusyError(f"Session is busy: {session_id}")

        try:
            # Reload after acquiring the lock because the session may have been closed in the meantime
            session = self.get_session(session_id)
            if not session.is_active:
                raise SessionClosedError(f"Session is closed: {session_id}")
            yield session
        finally:
            lock.release()

    def end_session(self, session_id: str) -> None:
        """Close an active conversation session."""

        with self._session_operation(session_id) as session:
            closed_session = replace(session, ended_at=datetime.now(timezone.utc))

            self.logger.finish(session_id)
            self.session_store.save(closed_session)


    def chat(self, session_id: str, utterance: str) -> ChatResult:
        """Process one learner message."""

        if not utterance.strip():
            raise InvalidUtteranceError("Utterance must not be empty.")

        with self._session_operation(session_id) as session:
            return self._process_turn(session, utterance)

    def _process_turn(self, session: ConversationSession, utterance: str) -> ChatResult:
        """Execute the detector and tutor pipeline."""

        session_id = session.id
        profile = session.learner_profile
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
                turn["effective_tutor_instructions"] = getattr(error, "effective_instructions", None)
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
            raise LearnerNotFoundError(f"Unknown learner: {learner_id}")

        return profile

    def update_learner_profile(self, learner_id: str, profile: LearnerProfile) -> None:
        """Replace an existing learner profile."""

        self.get_learner_profile(learner_id)

        self.learner_store.save(learner_id, profile)