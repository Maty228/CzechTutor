
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from czechtutor.bootstrap import build_application
from czechtutor.config import Settings


class TestBootstrap(unittest.TestCase):

    def test_build_application(self):
        settings = Settings(
            api_key="fake-test-key",
            model="test-model",
        )

        with TemporaryDirectory() as directory:
            app = build_application(
                settings=settings,
                log_directory=Path(directory),
            )

            self.addCleanup(app.close)

            self.assertIsNotNone(app.conversation)
            self.assertEqual(
                app.metadata["model"],
                "test-model",
            )

            prompts = app.metadata["prompts"]

            self.assertEqual(
                prompts["detector"]["version"],
                "v3",
            )
            self.assertEqual(
                prompts["tutor"]["version"],
                "v3",
            )

            for prompt in prompts.values():
                expected_hash = hashlib.sha256(
                    prompt["instructions"].encode("utf-8")
                ).hexdigest()[:12]

                self.assertEqual(
                    prompt["hash"],
                    expected_hash,
                )

    def test_independent_model_configuration(self):
        settings = Settings(
            api_key="fake-test-key",
            model="default-model",
            detector_model="detector-test",
            tutor_model="tutor-test",
        )

        with TemporaryDirectory() as directory:
            app = build_application(
                settings=settings,
                log_directory=Path(directory),
            )

        self.addCleanup(app.close)

        self.assertEqual(
            app.metadata["models"]["detector"], "detector-test"
        )

        self.assertEqual(
            app.metadata["models"]["tutor"], "tutor-test"
        )

        self.assertEqual(app.metadata["model"], "mixed")


if __name__ == "__main__":
    unittest.main()
