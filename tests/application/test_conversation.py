
import json
import tempfile
import unittest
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
from czechtutor.domain.learner import LearnerProfile
from czechtutor.domain.models import (
    DetectionResult,
    DetectionRun,
    TutorOutput,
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
    def detect(self, utterance):
        raise ValueError("Invalid detection")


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

        self.assertIsNotNone(
            saved["turns"][0]["detection_error"]
        )


if __name__ == "__main__":
    unittest.main()
