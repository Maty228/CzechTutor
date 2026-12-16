
import unittest

from czechtutor.domain.models import (
    DetectionResult,
    LexicalSubstitution,
    Message,
)
from czechtutor.services.tutor import LLMTutor


class FakeLLM:
    def __init__(self, response: str):
        self.response = response
        self.messages = []

    def complete(self, messages):
        self.messages = list(messages)
        return self.response


class TestLLMTutor(unittest.TestCase):
    def test_reply_uses_detection_and_history(self):
        llm = FakeLLM(
            "Jasně, potřebuješ mléko. Jaké obvykle kupuješ?"
        )
        tutor = LLMTutor(llm, "Jsi CzechTutor.")

        detection = DetectionResult(
            spans=(
                LexicalSubstitution(
                    text="молоко",
                    candidate_language=None,
                    czech_equivalent="mléko",
                ),
            )
        )

        history = [
            Message(role="user", content="Dnes jdu nakupovat."),
            Message(role="assistant", content="Co potřebuješ koupit?"),
        ]

        result = tutor.generate_reply(
            "Potřebuju koupit молоко.",
            detection,
            history,
        )

        self.assertIn("mléko", result.reply)
        self.assertIn(
            '"czech_equivalent": "mléko"',
            result.effective_instructions,
        )

        self.assertEqual(
            llm.messages[-1],
            Message(role="user", content="Potřebuju koupit молоко."),
        )
        self.assertEqual(llm.messages[1:3], history)

    def test_detection_unavailable(self):
        llm = FakeLLM("Co jsi dnes dělal?")
        tutor = LLMTutor(llm, "Jsi CzechTutor.")

        result = tutor.generate_reply(
            "Ahoj",
            None,
            [],
        )

        self.assertIn(
            "Lexical analysis was unavailable",
            result.effective_instructions,
        )




if __name__ == "__main__":
    unittest.main()
