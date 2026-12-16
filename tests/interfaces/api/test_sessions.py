
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

from fastapi.testclient import TestClient

from czechtutor.adapters.storage.learner_memory import (
    InMemoryLearnerStore,
)
from czechtutor.adapters.storage.memory import (
    InMemoryConversationStore,
)
from czechtutor.adapters.storage.session_memory import (
    InMemorySessionStore,
)
from czechtutor.application.conversation import (
    ConversationService,
)
from czechtutor.bootstrap import Application
from czechtutor.domain.models import (
    DetectionResult,
    DetectionRun,
    TutorOutput,
)
from czechtutor.domain.ports import (
    LexicalDetector,
    Tutor,
    SessionLogger,
)
from czechtutor.interfaces.api.app import create_app
from czechtutor.services.tutor import LLMTutor


class TestSessionEndpoints(unittest.TestCase):

    BASE_URL = "/api/v1/sessions"
    LEARNERS_URL = "/api/v1/learners"

    def setUp(self):
        self.detector = Mock(spec=LexicalDetector)
        self.tutor = Mock(spec=Tutor)
        self.logger = Mock(spec=SessionLogger)

        self.detector.detect.return_value = DetectionRun(
            result=DetectionResult(),
            raw_output='{"spans":[]}',
        )

        self.tutor.generate_reply.return_value = TutorOutput(
            reply="Co jsi dnes dělal?",
            effective_instructions="Test tutor instructions",
        )

        self.conversation = ConversationService(
            detector=self.detector,
            tutor=self.tutor,
            store=InMemoryConversationStore(),
            logger=self.logger,
            learner_store=InMemoryLearnerStore(),
            session_store=InMemorySessionStore(),
        )

        application = Application(
            conversation=self.conversation,
            metadata={"model": "test-model"},
        )

        app = create_app(
            application_factory=lambda: application,
        )

        self.client = self.enterContext(
            TestClient(app)
        )

    def create_test_learner(self) -> str:
        response = self.client.post(
            self.LEARNERS_URL,
            json={
                "native_languages": ["uk"],
                "czech_level": "A2",
                "interests": ["Cooking"],
            },
        )

        self.assertEqual(response.status_code, 201)

        return response.json()["learner_id"]

    def create_test_session(
        self,
        learner_id: str | None = None,
    ) -> str:
        response = self.client.post(
            self.BASE_URL,
            json={"learner_id": learner_id},
        )

        self.assertEqual(response.status_code, 201)

        return response.json()["session_id"]


    def test_create_session_with_learner(self):
        learner_id = self.create_test_learner()

        response = self.client.post(
            self.BASE_URL,
            json={"learner_id": learner_id},
        )

        self.assertEqual(response.status_code, 201)

        data = response.json()

        self.assertTrue(data["session_id"])
        self.assertTrue(data["is_active"])
        self.assertIsNone(data["ended_at"])
        self.assertEqual(data["learner_id"], learner_id)

        session = self.conversation.get_session(
            data["session_id"]
        )

        self.assertEqual(
            session.learner_profile.czech_level,
            "A2",
        )

    def test_create_session_without_learner(self):
        response = self.client.post(
            self.BASE_URL,
            json={},
        )

        self.assertEqual(response.status_code, 201)
        self.assertIsNone(response.json()["learner_id"])
        self.assertTrue(response.json()["is_active"])

    def test_create_session_with_unknown_learner(self):
        response = self.client.post(
            self.BASE_URL,
            json={"learner_id": "unknown"},
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json(),
            {"detail": "Learner not found"},
        )

    def test_get_session(self):
        session_id = self.create_test_session()

        response = self.client.get(
            f"{self.BASE_URL}/{session_id}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["session_id"],
            session_id,
        )
        self.assertTrue(response.json()["is_active"])


    def test_send_message_and_get_history(self):
        session_id = self.create_test_session()

        response = self.client.post(
            f"{self.BASE_URL}/{session_id}/messages",
            json={"utterance": "Ahoj"},
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json(),
            {"reply": "Co jsi dnes dělal?"},
        )

        self.detector.detect.assert_called_once()
        self.tutor.generate_reply.assert_called_once()

        response = self.client.get(
            f"{self.BASE_URL}/{session_id}/messages"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json(),
            {
                "session_id": session_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Ahoj",
                    },
                    {
                        "role": "assistant",
                        "content": "Co jsi dnes dělal?",
                    },
                ],
            },
        )

    def test_multiple_messages(self):
        session_id = self.create_test_session()

        utterances = [
            "Ahoj",
            "Dnes jsem vařil.",
            "Mám rád polévku.",
        ]

        for utterance in utterances:
            response = self.client.post(
                f"{self.BASE_URL}/{session_id}/messages",
                json={"utterance": utterance},
            )

            self.assertEqual(response.status_code, 200)

        response = self.client.get(
            f"{self.BASE_URL}/{session_id}/messages"
        )

        self.assertEqual(response.status_code, 200)

        messages = response.json()["messages"]

        self.assertEqual(len(messages), 6)

        user_messages = [
            message["content"]
            for message in messages
            if message["role"] == "user"
        ]

        self.assertEqual(user_messages, utterances)

    def test_empty_history(self):
        session_id = self.create_test_session()

        response = self.client.get(
            f"{self.BASE_URL}/{session_id}/messages"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["messages"], [])


    def test_invalid_utterances(self):
        session_id = self.create_test_session()

        invalid_requests = [
            {},
            {"utterance": ""},
            {"utterance": "   "},
            {"utterance": None},
            {"utterance": "a" * 4001},
            {
                "utterance": "Ahoj",
                "unexpected_field": True,
            },
        ]

        for body in invalid_requests:
            with self.subTest(body=body):
                response = self.client.post(
                    f"{self.BASE_URL}/{session_id}/messages",
                    json=body,
                )

                self.assertEqual(
                    response.status_code,
                    422,
                )

        self.detector.detect.assert_not_called()
        self.tutor.generate_reply.assert_not_called()

    def test_unknown_session_operations(self):
        url = f"{self.BASE_URL}/unknown"

        responses = [
            self.client.get(url),
            self.client.get(f"{url}/messages"),
            self.client.post(
                f"{url}/messages",
                json={"utterance": "Ahoj"},
            ),
            self.client.post(f"{url}/end"),
        ]

        for response in responses:
            self.assertEqual(response.status_code, 404)
            self.assertEqual(
                response.json(),
                {"detail": "Session not found"},
            )


    def test_end_session(self):
        session_id = self.create_test_session()

        message_url = (
            f"{self.BASE_URL}/{session_id}/messages"
        )

        response = self.client.post(
            message_url,
            json={"utterance": "Ahoj"},
        )

        self.assertEqual(response.status_code, 200)

        response = self.client.post(
            f"{self.BASE_URL}/{session_id}/end"
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["is_active"])
        self.assertIsNotNone(response.json()["ended_at"])

        self.logger.finish.assert_called_once_with(
            session_id
        )

        # History remains available after closing.
        response = self.client.get(message_url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            len(response.json()["messages"]),
            2,
        )

        # New messages are no longer accepted.
        response = self.client.post(
            message_url,
            json={"utterance": "Jsi tam?"},
        )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(
            response.json(),
            {"detail": "Session is closed"},
        )

        # A session cannot be closed twice.
        response = self.client.post(
            f"{self.BASE_URL}/{session_id}/end"
        )

        self.assertEqual(response.status_code, 409)
        self.tutor.generate_reply.assert_called_once()


    def test_independent_sessions(self):
        first_learner = self.create_test_learner()
        second_learner = self.create_test_learner()

        first = self.create_test_session(first_learner)
        second = self.create_test_session(second_learner)

        self.assertNotEqual(first, second)

        for session_id, utterance in [
            (first, "První student"),
            (second, "Druhý student"),
        ]:
            response = self.client.post(
                f"{self.BASE_URL}/{session_id}/messages",
                json={"utterance": utterance},
            )

            self.assertEqual(response.status_code, 200)

        first_history = self.client.get(
            f"{self.BASE_URL}/{first}/messages"
        ).json()["messages"]

        second_history = self.client.get(
            f"{self.BASE_URL}/{second}/messages"
        ).json()["messages"]

        self.assertEqual(len(first_history), 2)
        self.assertEqual(len(second_history), 2)

        self.assertEqual(
            first_history[0]["content"],
            "První student",
        )

        self.assertEqual(
            second_history[0]["content"],
            "Druhý student",
        )

    def test_profile_snapshot_after_update(self):
        learner_id = self.create_test_learner()

        first_session = self.create_test_session(
            learner_id
        )

        response = self.client.put(
            f"{self.LEARNERS_URL}/{learner_id}",
            json={
                "native_languages": ["uk"],
                "czech_level": "B1",
                "interests": ["Cooking"],
            },
        )

        self.assertEqual(response.status_code, 200)

        second_session = self.create_test_session(
            learner_id
        )

        self.client.post(
            f"{self.BASE_URL}/{first_session}/messages",
            json={"utterance": "Ahoj"},
        )

        old_profile = (
            self.detector.detect.call_args.kwargs["profile"]
        )

        self.assertEqual(old_profile.czech_level, "A2")

        self.client.post(
            f"{self.BASE_URL}/{second_session}/messages",
            json={"utterance": "Ahoj"},
        )

        new_profile = (
            self.detector.detect.call_args.kwargs["profile"]
        )

        self.assertEqual(new_profile.czech_level, "B1")


    def test_detector_failure_does_not_stop_chat(self):
        session_id = self.create_test_session()

        self.detector.detect.side_effect = ValueError(
            "Detector unavailable"
        )

        response = self.client.post(
            f"{self.BASE_URL}/{session_id}/messages",
            json={"utterance": "Ahoj"},
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json(),
            {"reply": "Co jsi dnes dělal?"},
        )

        self.tutor.generate_reply.assert_called_once()
        self.logger.record.assert_called_once()



    def test_session_management_does_not_call_llms(self):
        learner_id = self.create_test_learner()
        session_id = self.create_test_session(learner_id)

        self.client.get(
            f"{self.BASE_URL}/{session_id}"
        )

        self.client.get(
            f"{self.BASE_URL}/{session_id}/messages"
        )

        self.client.post(
            f"{self.BASE_URL}/{session_id}/end"
        )

        self.detector.detect.assert_not_called()
        self.tutor.generate_reply.assert_not_called()


    def test_concurrent_requests(self):
        first = self.create_test_session()
        second = self.create_test_session()

        started = Event()
        release = Event()

        def blocking_detect(utterance, *, profile=None):
            if utterance == "Block":
                started.set()

                if not release.wait(timeout=10):
                    raise TimeoutError(
                        "Detector was not released"
                    )

            return self.detector.detect.return_value

        self.detector.detect.side_effect = blocking_detect

        with ThreadPoolExecutor(max_workers=2) as executor:
            first_request = executor.submit(
                self.client.post,
                f"{self.BASE_URL}/{first}/messages",
                json={"utterance": "Block"},
            )

            try:
                self.assertTrue(
                    started.wait(timeout=3)
                )

                # Second message in the same session.
                response = self.client.post(
                    f"{self.BASE_URL}/{first}/messages",
                    json={"utterance": "Another message"},
                )

                self.assertEqual(response.status_code, 409)
                self.assertEqual(
                    response.json(),
                    {"detail": "Session is busy"},
                )

                # Closing the busy session.
                response = self.client.post(
                    f"{self.BASE_URL}/{first}/end"
                )

                self.assertEqual(response.status_code, 409)

                # Different sessions remain available.
                second_request = executor.submit(
                    self.client.post,
                    f"{self.BASE_URL}/{second}/messages",
                    json={"utterance": "Ahoj"},
                )

                response = second_request.result(timeout=3)

                self.assertEqual(response.status_code, 200)

            finally:
                release.set()

            response = first_request.result(timeout=3)

            self.assertEqual(response.status_code, 200)

        # The first session must be available again.
        response = self.client.post(
            f"{self.BASE_URL}/{first}/messages",
            json={"utterance": "Continue"},
        )

        self.assertEqual(response.status_code, 200)


    def test_tutor_failure_and_recovery(self):
        session_id = self.create_test_session()

        provider = Mock()
        provider.complete.side_effect = RuntimeError(
            "Internal provider error"
        )

        failing_tutor = LLMTutor(
            provider,
            "Test tutor instructions",
        )

        self.tutor.generate_reply.side_effect = (
            failing_tutor.generate_reply
        )

        url = f"{self.BASE_URL}/{session_id}/messages"

        response = self.client.post(
            url,
            json={"utterance": "Ahoj"},
        )

        self.assertEqual(response.status_code, 502)

        recorded_turn = self.logger.record.call_args.args[1]

        self.assertIn(
            "Test tutor instructions",
            recorded_turn["effective_tutor_instructions"],
        )

        self.assertEqual(
            response.json(),
            {"detail": "Tutor could not generate a response"},
        )

        response = self.client.get(url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["messages"], [])

        # Restore the working tutor.
        self.tutor.generate_reply.side_effect = None

        response = self.client.post(
            url,
            json={"utterance": "Zkusíme znovu."},
        )

        self.assertEqual(response.status_code, 200)

