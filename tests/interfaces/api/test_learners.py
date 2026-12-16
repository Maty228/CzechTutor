
import unittest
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
from czechtutor.domain.ports import (
    LexicalDetector,
    Tutor,
    SessionLogger,
)
from czechtutor.interfaces.api.app import create_app


class TestLearnerEndpoints(unittest.TestCase):

    BASE_URL = "/api/v1/learners"

    def setUp(self):
        self.detector = Mock(spec=LexicalDetector)
        self.tutor = Mock(spec=Tutor)

        self.conversation = ConversationService(
            detector=self.detector,
            tutor=self.tutor,
            store=InMemoryConversationStore(),
            logger=Mock(spec=SessionLogger),
            learner_store=InMemoryLearnerStore(),
            session_store=InMemorySessionStore(),
        )

        application = Application(
            conversation=self.conversation,
            metadata={},
        )

        app = create_app(
            application_factory=lambda: application,
        )

        self.client = self.enterContext(
            TestClient(app)
        )

        self.profile = {
            "native_languages": ["uk"],
            "other_languages": [
                {
                    "code": "en",
                    "proficiency": "B2",
                }
            ],
            "czech_level": "A2",
            "learning_goals": [
                "Everyday conversation",
            ],
            "interests": ["Cooking"],
            "address_form": "informal",
        }

    def create_test_learner(self) -> str:
        response = self.client.post(
            self.BASE_URL,
            json=self.profile,
        )

        self.assertEqual(response.status_code, 201)

        return response.json()["learner_id"]

    def test_create_learner(self):
        response = self.client.post(
            self.BASE_URL,
            json=self.profile,
        )

        self.assertEqual(response.status_code, 201)

        data = response.json()

        self.assertTrue(data["learner_id"])
        self.assertEqual(data["profile"], self.profile)

        stored = self.conversation.get_learner_profile(
            data["learner_id"]
        )

        self.assertEqual(stored.czech_level, "A2")
        self.assertEqual(stored.native_languages, ("uk",))

    def test_get_learner(self):
        learner_id = self.create_test_learner()

        response = self.client.get(
            f"{self.BASE_URL}/{learner_id}"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json(),
            {
                "learner_id": learner_id,
                "profile": self.profile,
            },
        )

    def test_update_learner(self):
        learner_id = self.create_test_learner()

        updated = {
            **self.profile,
            "czech_level": "B1",
        }

        response = self.client.put(
            f"{self.BASE_URL}/{learner_id}",
            json=updated,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["profile"],
            updated,
        )

        response = self.client.get(
            f"{self.BASE_URL}/{learner_id}"
        )

        self.assertEqual(
            response.json()["profile"],
            updated,
        )

    def test_unknown_learner(self):
        response = self.client.get(
            f"{self.BASE_URL}/unknown"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json(),
            {"detail": "Learner not found"},
        )

    def test_update_unknown_learner(self):
        response = self.client.put(
            f"{self.BASE_URL}/unknown",
            json=self.profile,
        )

        self.assertEqual(response.status_code, 404)

    def test_invalid_czech_level(self):
        response = self.client.post(
            self.BASE_URL,
            json={"czech_level": "A5"},
        )

        self.assertEqual(response.status_code, 422)

    def test_invalid_language_code(self):
        response = self.client.post(
            self.BASE_URL,
            json={
                "native_languages": ["English"],
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_duplicate_languages(self):
        response = self.client.post(
            self.BASE_URL,
            json={
                "native_languages": ["uk"],
                "other_languages": [
                    {"code": "uk"}
                ],
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_unknown_field(self):
        response = self.client.post(
            self.BASE_URL,
            json={"czech_levell": "A2"},
        )

        self.assertEqual(response.status_code, 422)

    def test_empty_profile(self):
        response = self.client.post(
            self.BASE_URL,
            json={},
        )

        self.assertEqual(response.status_code, 201)

        profile = response.json()["profile"]

        self.assertIsNone(profile["czech_level"])
        self.assertEqual(profile["native_languages"], [])

    def test_independent_learners(self):
        first_id = self.create_test_learner()
        second_id = self.create_test_learner()

        self.assertNotEqual(first_id, second_id)

        response = self.client.put(
            f"{self.BASE_URL}/{first_id}",
            json={
                **self.profile,
                "czech_level": "B2",
            },
        )

        self.assertEqual(response.status_code, 200)

        response = self.client.get(
            f"{self.BASE_URL}/{second_id}"
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["profile"]["czech_level"],
            "A2",
        )

    def test_profile_operations_do_not_call_llms(self):
        learner_id = self.create_test_learner()

        self.client.get(
            f"{self.BASE_URL}/{learner_id}"
        )

        self.client.put(
            f"{self.BASE_URL}/{learner_id}",
            json=self.profile,
        )

        self.detector.detect.assert_not_called()
        self.tutor.generate_reply.assert_not_called()


if __name__ == "__main__":
    unittest.main()
