
import argparse
from contextlib import closing

from czechtutor.bootstrap import build_application
from czechtutor.domain.learner import (
    KnownLanguage,
    LearnerProfile,
)
from czechtutor.interfaces.cli import run_cli


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CzechTutor CLI"
    )

    parser.add_argument(
        "--demo-profile",
        action="store_true",
        help="Use a synthetic learner profile.",
    )

    args = parser.parse_args()

    with closing(build_application()) as application:

        learner_id = None

        if args.demo_profile:
            profile = LearnerProfile(
                native_languages=("uk",),
                other_languages=(
                    KnownLanguage("en", "B2"),
                ),
                czech_level="A2",
                interests=("Cooking", "Travelling"),
                learning_goals=(
                    "Everyday conversation",
                ),
                address_form="informal",
            )

            learner_id = (
                application.conversation.create_learner(
                    profile
                )
            )

            print("Demo learner profile enabled.")
            print("Native language: Ukrainian")
            print("Other language: English (B2)")
            print("Czech level: A2")
            print()

        run_cli(
            application.conversation,
            application.metadata,
            learner_id=learner_id,
        )


if __name__ == "__main__":
    main()
