
import unittest
from dataclasses import replace
from datetime import datetime, timezone

from czechtutor.adapters.storage.session_memory import (
    InMemorySessionStore,
)
from czechtutor.domain.session import ConversationSession


class TestSessionStore(unittest.TestCase):

    def setUp(self):
        self.store = InMemorySessionStore()

        self.session = ConversationSession(
            id="session_1",
            learner_id=None,
            learner_profile=None,
            created_at=datetime.now(timezone.utc),
        )

    def test_save_and_get(self):
        self.store.save(self.session)

        self.assertEqual(
            self.store.get("session_1"),
            self.session,
        )

    def test_unknown_session(self):
        self.assertIsNone(
            self.store.get("unknown")
        )

    def test_active_session(self):
        self.assertTrue(self.session.is_active)

    def test_close_session(self):
        self.store.save(self.session)

        closed = replace(
            self.session,
            ended_at=datetime.now(timezone.utc),
        )

        self.store.save(closed)

        self.assertFalse(
            self.store.get("session_1").is_active
        )

        self.assertTrue(self.session.is_active)


if __name__ == "__main__":
    unittest.main()
