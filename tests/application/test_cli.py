
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from czechtutor.domain.models import (
    ChatResult,
    DetectionResult,
)
from czechtutor.interfaces.cli import run_cli


class TestCLI(unittest.TestCase):

    def test_conversation_and_exit(self):
        conversation = MagicMock()

        conversation.start_session.return_value = (
            "test-session"
        )

        conversation.chat.return_value = ChatResult(
            reply="Co jsi dnes dělal?",
            detection=DetectionResult(),
        )

        metadata = {"model": "test-model"}

        with (
            patch(
                "builtins.input",
                side_effect=["Ahoj", "/exit"],
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            run_cli(conversation, metadata)

        conversation.start_session.assert_called_once_with(
            metadata, learner_id=None
        )

        conversation.chat.assert_called_once_with(
            session_id="test-session",
            utterance="Ahoj",
        )

        conversation.end_session.assert_called_once_with(
            "test-session"
        )

        self.assertIn(
            "Co jsi dnes dělal?",
            output.getvalue(),
        )


if __name__ == "__main__":
    unittest.main()
