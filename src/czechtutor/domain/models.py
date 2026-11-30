from dataclasses import dataclass, field
from typing import Literal

@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant"]
    content: str

@dataclass(frozen=True)
class LexicalSubstitution:
    text: str
    candidate_language: str | None
    czech_equivalent: str

@dataclass(frozen=True)
class DetectionResult:
    spans: tuple[LexicalSubstitution, ...] = field(default_factory=tuple)

@dataclass(frozen=True)
class ChatResult:
    reply: str
    detection: DetectionResult | None
    detection_error: str | None = None

@dataclass(frozen=True)
class DetectionRun:
    result: DetectionResult
    raw_output: str

@dataclass(frozen=True)
class TutorOutput:
    reply: str
    effective_instructions: str

