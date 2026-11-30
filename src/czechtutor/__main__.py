
from czechtutor.bootstrap import build_application
from czechtutor.interfaces.cli import run_cli


def main() -> None:
    application = build_application()

    run_cli(
        conversation=application.conversation,
        metadata=application.metadata,
    )


if __name__ == "__main__":
    main()
