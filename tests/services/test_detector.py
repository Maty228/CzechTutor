
import unittest
import json

from czechtutor.domain.learner import LearnerProfile
from czechtutor.services.learner_context import DETECTOR_PROFILE_INSTRUCTIONS
from czechtutor.domain.models import Message
from czechtutor.services.detector import LLMLexicalDetector


class FakeLLM:
    def __init__(self, response: str):
        self.response = response
        self.messages = []

    def complete(self, messages):
        self.messages = list(messages)
        return self.response


class TestLLMLexicalDetector(unittest.TestCase):
    def test_detects_substitution(self):
        raw = (
            '{"spans":[{"text":"молоко",'
            '"candidate_language":null,'
            '"czech_equivalent":"mléko"}]}'
        )
        llm = FakeLLM(raw)
        detector = LLMLexicalDetector(llm, "Detect substitutions.")

        result = detector.detect("Potřebuju koupit молоко.")

        self.assertEqual(result.raw_output, raw)
        self.assertEqual(len(result.result.spans), 1)
        self.assertEqual(result.result.spans[0].text, "молоко")
        self.assertEqual(
            result.result.spans[0].czech_equivalent, "mléko"
        )
        self.assertEqual(
            llm.messages[0],
            Message(role="system", content="Detect substitutions."),
        )

    def test_no_substitution(self):
        detector = LLMLexicalDetector(
            FakeLLM('{"spans":[]}'),
            "Detect substitutions.",
        )

        result = detector.detect("Dnes jsem byl v knihovně.")

        self.assertEqual(result.result.spans, ())

    def test_invalid_span_is_rejected(self):
        detector = LLMLexicalDetector(
            FakeLLM(
                '{"spans":[{"text":"hello",'
                '"candidate_language":"en",'
                '"czech_equivalent":"ahoj"}]}'
            ),
            "Detect substitutions.",
        )

        with self.assertRaises(ValueError):
            detector.detect("Dnes jsem byl v knihovně.")

    def test_detects_multiple_substitutions(self):
        raw = (
            '{"spans":['
            '{"text":"молоко","candidate_language":null,'
            '"czech_equivalent":"mléko"},'
            '{"text":"хлеб","candidate_language":"ru",'
            '"czech_equivalent":"chléb"}'
            ']}'
        )

        detector = LLMLexicalDetector(
            FakeLLM(raw),
            "Detect substitutions.",
        )

        result = detector.detect("Koupím молоко a хлеб.")

        self.assertEqual(len(result.result.spans), 2)

    def test_detector_uses_profile_instructions(self):
        llm = FakeLLM('{"spans":[]}')

        detector = LLMLexicalDetector(
            llm,
            "Detect substitutions.",
        )

        profile = LearnerProfile(
            native_languages=("uk",),
            czech_level="A2",
        )

        detector.detect(
            "Ahoj",
            profile=profile,
        )

        self.assertIn(
            DETECTOR_PROFILE_INSTRUCTIONS,
            llm.messages[0].content,
        )

        payload = json.loads(llm.messages[-1].content)

        self.assertEqual(
            payload["utterance"],
            "Ahoj",
        )

        self.assertEqual(
            payload["learner_profile"]["native_languages"],
            ["uk"],
        )

        self.assertEqual(
            payload["learner_profile"]["czech_level"],
            "A2",
        )


if __name__ == "__main__":
    unittest.main()
