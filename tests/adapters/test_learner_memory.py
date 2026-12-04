
import unittest

from czechtutor.adapters.storage.learner_memory import (
    InMemoryLearnerStore,
)
from czechtutor.domain.learner import LearnerProfile


class TestLearnerStore(unittest.TestCase):

    def setUp(self):
        self.store = InMemoryLearnerStore()

    def test_save_and_get(self):
        profile = LearnerProfile(
            native_languages=("uk",),
            czech_level="A2",
        )

        self.store.save("student_1", profile)

        self.assertEqual(
            self.store.get("student_1"),
            profile,
        )

    def test_unknown_learner(self):
        self.assertIsNone(
            self.store.get("unknown")
        )

    def test_update_profile(self):
        first = LearnerProfile(czech_level="A2")
        second = LearnerProfile(czech_level="B1")

        self.store.save("student_1", first)
        self.store.save("student_1", second)

        self.assertEqual(
            self.store.get("student_1"),
            second,
        )

    def test_independent_learners(self):
        first = LearnerProfile(czech_level="A1")
        second = LearnerProfile(czech_level="B2")

        self.store.save("student_1", first)
        self.store.save("student_2", second)

        self.assertEqual(
            self.store.get("student_1"),
            first,
        )

        self.assertEqual(
            self.store.get("student_2"),
            second,
        )
