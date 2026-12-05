import json
from dataclasses import asdict
from typing import Any

from czechtutor.application.conversation import ConversationService

def run_cli(conversation: ConversationService, metadata: dict[str, Any], *, learner_id: str | None = None) -> None:

    """Run an interactive CzechTutor conversation."""
    session_id = conversation.start_session(metadata, learner_id=learner_id)

    print("Welcome to CzechTutor!")
    print("Write Czech messages. Type /exit to quit.")
    print(f"Session: {session_id}\n")

    try:
        while True:
            try:
                utterance = input("You: ").strip()

            except (EOFError, KeyboardInterrupt):
                print()
                break

            if utterance == "/exit":
                break

            if not utterance:
                continue

            try:
                result = conversation.chat(
                    session_id=session_id,
                    utterance=utterance
                )
            except KeyboardInterrupt:
                print("\nRequest interrupted.")
                continue

            except Exception as error:
                print(f"Request failed: " f"{type(error).__name__}: {error}\n")
                continue

            if result.detection is not None:
                detection_json = json.dumps(
                    asdict(result.detection),
                    ensure_ascii=False
                )
                print(f"Detection: {detection_json}")
            else:
                print("Detection unavailable:", result.detection_error)
            print(f"CzechTutor: {result.reply}\n")
    finally:
        conversation.end_session(session_id)
        print(f"\nExperiment saved: {session_id}")

    print("Goodbye!")

