import json
from collections.abc import Sequence

from czechtutor.domain.models import (
    DetectionResult,
    Message,
    TutorOutput,
)

from czechtutor.domain.learner import LearnerProfile

from czechtutor.services.learner_context import (
    TUTOR_PROFILE_INSTRUCTIONS,
    build_tutor_context,
    build_profiled_utterance,
)

from czechtutor.domain.ports import LLMProvider

class TutorGenerationError(RuntimeError):
    def __init__(self, message: str, effective_instructions: str):
        super().__init__(message)
        self.effective_instructions = effective_instructions

class LLMTutor:
    def __init__(
            self,
            llm: LLMProvider,
            instructions: str,
            history_limit: int = 10
    ) -> None:
        if history_limit < 0:
            raise ValueError("history_limit must be non-negative")

        self.llm = llm
        self.instructions = instructions
        self.history_limit = history_limit

    def build_instructions(self, detection: DetectionResult | None) -> str:
        instructions = self.instructions

        if detection is None:
            return(
                instructions
                + "\nLexical analysis was unavailable for this turn."
            )

        data = {
            "spans": [
                {
                    "text": span.text,
                    "candidate_language": span.candidate_language,
                    "czech_equivalent": span.czech_equivalent,
                }
                for span in detection.spans
            ]
        }

        return (
            instructions
            + "\nLexical analysis for the current message:\n"
            + json.dumps(data, ensure_ascii=False)
        )

    def generate_reply(
            self,
            utterance: str,
            detection: DetectionResult | None,
            history: Sequence[Message],
            *,
            profile: LearnerProfile | None = None,
    ) -> TutorOutput:
        instructions = self.build_instructions(detection)

        context = build_tutor_context(profile)

        if context:
            instructions += "\n\n" + TUTOR_PROFILE_INSTRUCTIONS

        user_content = build_profiled_utterance(utterance, context)



        recent_history = (
            list(history[-self.history_limit:])
            if self.history_limit > 0
            else []
        )

        messages = [
            Message(role="system", content=instructions),
            *recent_history,
            Message(role="user", content=user_content),

        ]

        try:
            reply = self.llm.complete(messages)
        except Exception as error:
            raise TutorGenerationError(
                str(error),
                effective_instructions=instructions,
            ) from error

        return TutorOutput(reply=reply, effective_instructions=instructions)