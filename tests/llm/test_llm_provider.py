import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from czechtutor.config import Settings
from czechtutor.domain.models import Message
from czechtutor.adapters.llm.openai_compatible import  OpenAICompatibleProvider

class TestOpenAiCompatibleProvider(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        self.settings = Settings(
            api_key="test_key",
            model="test_model",
        )

        self.provider = OpenAICompatibleProvider(
            settings=self.settings,
            client=self.client,
        )

    def test_complete_returns_response(self):
        self.client.chat.completions.create.return_value = (
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Ahoj! Jak se máš?"
                        )
                    )
                ]
            )
        )

        messages = [
            Message(role="system", content="Mluv česky."),
            Message(role="user", content="Ahoj"),
        ]

        result = self.provider.complete(messages)

        self.assertEqual(result, "Ahoj! Jak se máš?")

        self.client.chat.completions.create.assert_called_once_with(
            model="test_model",
            messages=[
                {"role": "system", "content": "Mluv česky."},
                {"role": "user", "content": "Ahoj"},
            ],
        )

        def test_complete_rejects_empty_response(self):
            self.client.chat.completions.create.return_value = (
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=None)
                        )
                    ]
                )
            )

            with self.assertRaises(ValueError):
                self.provider.complete([
                    Message(role="user", content="Ahoj")
                ])

    if __name__ == "__main__":
        unittest.main()
