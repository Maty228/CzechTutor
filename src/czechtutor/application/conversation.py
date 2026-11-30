import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from czechtutor.domain.models import ChatResult
from czechtutor.domain.ports import (
    ConversationStore,
    LexicalDetector,
    SessionLogger,
    Tutor
)


def create_session_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}_{uuid.uuid4().hex[:6]}"

def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")

class ConversationService:
    def __init__(
            self,
            detector: LexicalDetector,
            tutor: Tutor,
            store: ConversationStore,
            logger: SessionLogger,
    ) -> None:
        self.detector = detector
        self.tutor = tutor
        self.store = store
        self.logger = logger

    def start_session(self, metadata: dict[str, Any]) -> str:
        session_id = create_session_id()
        self.logger.start(session_id, metadata)
        return session_id

    def end_session(self, session_id: str) -> None:
        self.logger.finish(session_id)

    def chat(self, session_id: str, utterance: str) -> ChatResult:
        if not utterance.strip():
            raise ValueError("Utterance must not be empty.")

        history = self.store.get_history(session_id)

        turn = {
            "timestamp": now(),
            "learner_utterance": utterance,
            "raw_detection_output": None,
            "detection": None,
            "detection_error": None,
            "detection_latency_ms": None,
            "effective_tutor_instructions": None,
            "tutor_reply": None,
            "tutor_error": None,
            "tutor_latency_ms": None,
        }

        detection = None

        try:
            # Step 1: Lexical analysis
            started = time.perf_counter()

            try:
                run = self.detector.detect(utterance)

                detection = run.result
                turn["raw_detection_output"] = run.raw_output
                turn["detection"] = asdict(detection)
            except Exception as error:
                turn["detection_error"] = (
                    f"{type(error).__name__}: {error}"
                )
                turn["raw_detection_output"] = getattr(
                    error, "raw_output", None
                )
            finally:
                turn["tutor_latency_ms"] = round(
                    (time.perf_counter() - started) * 1000, 1
                )

            # Step 2: Tutor response
            started = time.perf_counter()

            try:
                output= self.tutor.generate_reply(
                    utterance=utterance,
                    detection=detection,
                    history=history,
                )

                turn["effective_tutor_instructions"] = output.effective_instructions
                turn["tutor_reply"] = output.reply

                self.store.append_turn(
                    session_id=session_id,
                    utterance=utterance,
                    reply=output.reply,
                )

                return ChatResult(reply=output.reply, detection=detection, detection_error=turn["detection_error"])

            except Exception as error:
                turn["tutor_error"] = f"{type(error).__name__}: {error}"
                turn["effective_tutor_instructions"] = getattr(error, "effective_tutor_instructions", None)
                raise


            finally:
                turn["tutor_latency_ms"] = round(
                    (time.perf_counter() - started) * 1000, 1
                )
        finally:
            # Record every attempted turn, including failures.
            self.logger.record(session_id, turn)