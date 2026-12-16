
import json
import tempfile
import unittest
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from pathlib import Path

from czechtutor.adapters.storage.learner_memory import InMemoryLearnerStore
from czechtutor.application.conversation import (
    ConversationService,
)
from czechtutor.adapters.storage.json_logger import (
    JsonSessionLogger,
)
from czechtutor.adapters.storage.memory import (
    InMemoryConversationStore,
)
from czechtutor.adapters.storage.session_memory import (
    InMemorySessionStore,
)
from czechtutor.domain.learner import LearnerProfile
from czechtutor.domain.models import (
    DetectionResult,
    DetectionRun,
    TutorOutput,
)

from czechtutor.domain.errors import (
    LearnerNotFoundError,
    SessionNotFoundError,
    SessionClosedError,
    SessionBusyError,
    InvalidUtteranceError,
)


class FakeDetector:
    def detect(self, utterance, *, profile: LearnerProfile | None = None):
        return DetectionRun(
            result=DetectionResult(),
            raw_output='{"spans":[]}',
        )


class FakeTutor:
    def generate_reply(self, utterance, detection, history, *, profile: LearnerProfile | None = None):
        return TutorOutput(
            reply="Co jsi dnes dělal?",
            effective_instructions="Test tutor instructions",
        )


class FailingDetector:
    def detect(self, utterance, *, profile: LearnerProfile | None = None):
        raise ValueError("Invalid detection")


class BlockingDetector(FakeDetector):
    """Detector that allows controlled concurrent testing."""

    def __init__(self):
        self.started = Event()
        self.release = Event()

    def detect(
        self,
        utterance,
        *,
        profile: LearnerProfile | None = None,
    ):
        if utterance == "Block":
            self.started.set()

            if not self.release.wait(timeout=10):
                raise TimeoutError(
                    "Test detector was not released."
                )

        return super().detect(
            utterance,
            profile=profile,
        )


class TestConversationService(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.directory = Path(self.temp_dir.name)
        self.store = InMemoryConversationStore()
        self.logger = JsonSessionLogger(self.directory)

        self.metadata = {
            "model": "test-model",
            "provider_url": "https://example.test/v1",
            "prompts": {},
        }

    def make_service(self, detector):
        return ConversationService(
            detector=detector,
            tutor=FakeTutor(),
            store=self.store,
            logger=self.logger,
            learner_store=InMemoryLearnerStore(),
            session_store=InMemorySessionStore(),
        )

    def test_successful_turn(self):
        service = self.make_service(FakeDetector())
        session_id = service.start_session(self.metadata)

        result = service.chat(session_id, "Ahoj")
        service.end_session(session_id)

        self.assertEqual(
            result.reply,
            "Co jsi dnes dělal?",
        )
        self.assertEqual(
            len(self.store.get_history(session_id)),
            2,
        )

        path = self.directory / f"{session_id}.json"
        saved = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(len(saved["turns"]), 1)
        self.assertEqual(
            saved["turns"][0]["detection"],
            {"spans": []},
        )
        self.assertIsNotNone(saved["ended_at"])

    def test_detector_failure_does_not_stop_tutor(self):
        service = self.make_service(FailingDetector())
        session_id = service.start_session(self.metadata)

        result = service.chat(session_id, "Ahoj")
        service.end_session(session_id)

        self.assertEqual(
            result.reply,
            "Co jsi dnes dělal?",
        )
        self.assertIsNone(result.detection)
        self.assertIsNotNone(result.detection_error)

        path = self.directory / f"{session_id}.json"
        saved = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(
            result.detection_error,
            "ValueError: Invalid detection",
        )

    def test_session_lifecycle(self):
        service = self.make_service(FakeDetector())

        session_id = service.start_session(self.metadata)

        self.assertTrue(
            service.get_session(session_id).is_active
        )

        service.chat(session_id, "Ahoj")
        service.end_session(session_id)

        session = service.get_session(session_id)

        self.assertFalse(session.is_active)
        self.assertIsNotNone(session.ended_at)

        self.assertEqual(
            len(service.get_history(session_id)),
            2,
        )

    def test_unknown_session(self):
        service = self.make_service(FakeDetector())

        with self.assertRaises(SessionNotFoundError):
            service.chat("unknown", "Ahoj")

    def test_closed_session(self):
        service = self.make_service(FakeDetector())

        session_id = service.start_session(self.metadata)
        service.end_session(session_id)

        with self.assertRaises(SessionClosedError):
            service.chat(session_id, "Ahoj")

    def test_unknown_learner(self):
        service = self.make_service(FakeDetector())

        with self.assertRaises(LearnerNotFoundError):
            service.start_session(
                self.metadata,
                learner_id="unknown",
            )

    def test_empty_utterance(self):
        service = self.make_service(FakeDetector())

        session_id = service.start_session(self.metadata)

        with self.assertRaises(InvalidUtteranceError):
            service.chat(session_id, "   ")

    def test_session_profile_snapshot(self):
        detector = Mock(wraps=FakeDetector())
        service = self.make_service(detector)

        service.tutor = Mock(wraps=FakeTutor())

        original = LearnerProfile(
            native_languages=("uk",),
            czech_level="A2",
        )

        updated = LearnerProfile(
            native_languages=("uk",),
            czech_level="B1",
        )

        learner_id = service.create_learner(original)

        first_session = service.start_session(
            self.metadata,
            learner_id=learner_id,
        )

        service.update_learner_profile(
            learner_id,
            updated,
        )

        second_session = service.start_session(
            self.metadata,
            learner_id=learner_id,
        )

        self.assertEqual(
            service.get_session(
                first_session
            ).learner_profile,
            original,
        )

        self.assertEqual(
            service.get_session(
                second_session
            ).learner_profile,
            updated,
        )

        service.chat(first_session, "Ahoj")

        detector.detect.assert_called_once_with(
            "Ahoj",
            profile=original,
        )

        self.assertEqual(
            service.tutor.generate_reply.call_args.kwargs[
                "profile"
            ],
            original,
        )

    def test_concurrent_session_operations(self):
        detector = BlockingDetector()
        service = self.make_service(detector)

        first_session = service.start_session(
            self.metadata
        )

        second_session = service.start_session(
            self.metadata
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            first_request = executor.submit(
                service.chat,
                first_session,
                "Block",
            )

            try:
                self.assertTrue(
                    detector.started.wait(timeout=3)
                )

                # Another message in the same session
                # must be rejected.
                with self.assertRaises(SessionBusyError):
                    service.chat(first_session, "Ahoj")

                # Closing the busy session must also
                # be rejected.
                with self.assertRaises(SessionBusyError):
                    service.end_session(first_session)

                # A different session must remain available.
                second_request = executor.submit(
                    service.chat,
                    second_session,
                    "Dobrý den",
                )

                result = second_request.result(timeout=3)

                self.assertEqual(
                    result.reply,
                    "Co jsi dnes dělal?",
                )

            finally:
                detector.release.set()

            result = first_request.result(timeout=3)
            self.assertIsNone(result.detection_error)

        # Verify that both histories remain independent.
        first_history = service.get_history(first_session)
        second_history = service.get_history(second_session)

        self.assertEqual(len(first_history), 2)
        self.assertEqual(len(second_history), 2)

        self.assertEqual(
            first_history[0].content,
            "Block",
        )

        self.assertEqual(
            second_history[0].content,
            "Dobrý den",
        )

        # Verify that the lock was released.
        service.end_session(first_session)
        service.end_session(second_session)

    def test_lock_released_after_tutor_failure(self):
        service = self.make_service(FakeDetector())

        session_id = service.start_session(self.metadata)

        service.tutor = Mock(
            wraps=FakeTutor()
        )

        service.tutor.generate_reply.side_effect = (
            RuntimeError("Tutor unavailable")
        )

        with self.assertRaises(RuntimeError):
            service.chat(session_id, "Ahoj")

        service.tutor.generate_reply.side_effect = None

        result = service.chat(session_id, "Zkusíme znovu.")

        self.assertEqual(
            result.reply,
            "Co jsi dnes dělal?",
        )

if __name__ == "__main__":
    unittest.main()
