import re
from dataclasses import dataclass
from typing import Literal

CEFRLevel = Literal[
    "A1", "A2", "B1", "B2", "C1", "C2"
]

AddressForm = Literal["informal", "formal"]

CEFR_LEVELS = frozenset({
    "A1", "A2", "B1", "B2", "C1", "C2"
})

def validate_language_code(code: str) -> None:
    if not re.fullmatch(r"[a-z]{2,3}", code):
        raise ValueError(f"Invalid language code: {code}")

def validate_cefr(level: CEFRLevel | None) -> None:
    if level is not None and level not in CEFR_LEVELS:
        raise ValueError(f"Invalid CEFR level: {level}")

@dataclass(frozen=True)
class KnownLanguage:
    """An additional language known by the learner."""

    code: str
    proficiency: CEFRLevel | None = None

    def __post_init__(self) -> None:
        validate_language_code(self.code)
        validate_cefr(self.proficiency)

@dataclass(frozen=True)
class LearnerProfile:
    """Explicitly provided information about a learner."""

    native_languages: tuple[str, ...] = ()
    other_languages: tuple[KnownLanguage, ...] = ()

    czech_level: CEFRLevel | None = None

    learning_goals: tuple[str, ...] = ()
    interests: tuple[str, ...] = ()

    address_form: AddressForm | None = None

    def __post_init__(self) -> None:
        for code in self.native_languages:
            validate_language_code(code)

        codes = (
            self.native_languages
            + tuple(language.code for language in self.other_languages)
        )

        if len(codes) != len(set(codes)):
            raise ValueError(f"Learner languages must be unique.")

        validate_cefr(self.czech_level)

        if self.address_form not in (None, "informal", "formal"):
            raise ValueError("Invalid address form.")

    @property
    def language_codes(self) -> tuple[str, ...]:
        """All explicitly declared source languages."""
        return (
            self.native_languages
            + tuple(language.code for language in self.other_languages)
        )