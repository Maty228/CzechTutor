import unittest
import json

from czechtutor.services.learner_context import (
    build_profiled_utterance,
)
from czechtutor.domain.learner import LearnerProfile
from czechtutor.services.learner_context import (
    build_detector_context,
    build_tutor_context,
)


class TestLearnerContext(unittest.TestCase):

    def setUp(self):
        self.profile = LearnerProfile(
            native_languages=("uk",),
            czech_level="A2",
            interests=("Cooking",),
            learning_goals=("Work",),
        )

    def test_detector_context(self):
        context = build_detector_context(
            self.profile
        )

        self.assertEqual(
            context["native_languages"],
            ["uk"],
        )
        self.assertNotIn("interests", context)
        self.assertNotIn("learning_goals", context)

    def test_tutor_context(self):
        context = build_tutor_context(
            self.profile
        )

        self.assertEqual(
            context["czech_level"], "A2"
        )
        self.assertEqual(
            context["interests"], ["Cooking"]
        )

    def test_missing_profile(self):
        self.assertEqual(
            build_detector_context(None), {}
        )
        self.assertEqual(
            build_tutor_context(None), {}
        )

    def test_utterance_without_profile(self):
        utterance = "Dnes jsem byl v práci."

        self.assertEqual(
            build_profiled_utterance(utterance, {}),
            utterance,
        )

    def test_utterance_with_profile(self):
        utterance = "Dnes jsem byl s friendem."

        context = build_detector_context(
            self.profile
        )

        result = build_profiled_utterance(
            utterance,
            context,
        )

        parsed = json.loads(result)

        self.assertEqual(
            parsed["utterance"],
            utterance,
        )

        self.assertEqual(
            parsed["learner_profile"],
            context,
        )

    def test_empty_profile(self):
        self.assertEqual(
            build_detector_context(LearnerProfile()),
            {},
        )

        self.assertEqual(
            build_tutor_context(LearnerProfile()),
            {},
        )


if __name__ == "__main__":
    unittest.main()
