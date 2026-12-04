import json

from czechtutor.domain.models import (
    DetectionResult,
    DetectionRun,
    LexicalSubstitution,
    Message,
)
from czechtutor.domain.learner import LearnerProfile

from czechtutor.services.learner_context import(
    DETECTOR_PROFILE_INSTRUCTIONS,
    build_detector_context,
    build_profiled_utterance
)

from czechtutor.domain.ports import LLMProvider

class DetectionParsingError(ValueError):
    def __init__(self, message: str, raw_output: str):
        super().__init__(message)
        self.raw_output = raw_output

class LLMLexicalDetector:
    def __init__(self, llm: LLMProvider, instructions: str) -> None:
        self.llm = llm
        self.instructions = instructions

    def detect(self, utterance: str, *, profile: LearnerProfile | None = None) -> DetectionRun:

        context = build_detector_context(profile)

        instructions = self.instructions

        if context:
            instructions += "\n\n" + DETECTOR_PROFILE_INSTRUCTIONS

        user_content = build_profiled_utterance(utterance, context)

        raw = self.llm.complete([
            Message(role="system", content=self.instructions),
            Message(role="user", content=user_content)
        ])

        try:
            result = self.parse_detection(raw, utterance)
        except (ValueError, IndexError) as error:
            raise DetectionParsingError(
                str(error),
                raw_output=raw,
            ) from error

        return DetectionRun(
            result=result,
            raw_output=raw
        )

    @staticmethod
    def parse_detection(raw: str, utterance: str) -> DetectionResult:

        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Detection must be a JSON object.")

        spans = data.get("spans")
        if not isinstance(spans, list):
            raise ValueError("Detection must contain a spans list.")

        substitutions = []

        for span in spans:
            if not isinstance(span, dict):
                raise ValueError("Invalid span object.")

            text = span.get("text")
            language = span.get("candidate_language")
            equivalent = span.get("czech_equivalent")

            if not isinstance(text, str) or not text:
                raise ValueError("Invalid span text.")

            if text not in utterance:
                raise ValueError("Detected expression is not in the utterance.")

            if language is not None and not isinstance(language, str):
                raise ValueError("Invalid candidate language.")

            if not isinstance(equivalent, str):
                raise ValueError("Invalid Czech equivalent.")

            substitutions.append(
                LexicalSubstitution(
                    text=text,
                    candidate_language=language,
                    czech_equivalent=equivalent
                )
            )

        return DetectionResult(spans=tuple(substitutions))