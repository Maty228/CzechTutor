
import unittest

from czechtutor.domain.learner import (
    KnownLanguage,
    LearnerProfile,
)


class TestLearnerProfile(unittest.TestCase):

    def test_empty_profile(self):
        profile = LearnerProfile()

        self.assertEqual(profile.language_codes, ())
        self.assertIsNone(profile.czech_level)

    def test_multiple_languages(self):
        profile = LearnerProfile(
            native_languages=("uk", "ru"),
            other_languages=(
                KnownLanguage("en", "B2"),
            ),
            czech_level="A2",
        )

        self.assertEqual(
            profile.language_codes,
            ("uk", "ru", "en"),
        )

    def test_duplicate_language(self):
        with self.assertRaises(ValueError):
            LearnerProfile(
                native_languages=("uk",),
                other_languages=(
                    KnownLanguage("uk"),
                ),
            )

    def test_invalid_language_code(self):
        with self.assertRaises(ValueError):
            KnownLanguage("English")

    def test_invalid_czech_level(self):
        with self.assertRaises(ValueError):
            LearnerProfile(czech_level="A5")

    def test_invalid_language_proficiency(self):
        with self.assertRaises(ValueError):
            KnownLanguage("en", "D1")


if __name__ == "__main__":
    unittest.main()
