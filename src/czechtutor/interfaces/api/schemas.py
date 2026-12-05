from typing import Annotated, Literal
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from czechtutor.domain.learner import AddressForm, CEFRLevel, KnownLanguage, LearnerProfile
from czechtutor.domain.session import ConversationSession

LanguageCode = Annotated[
    str,
    Field(pattern=r"^[a-z]{2,3}$")
]

class KnownLanguageSchema(BaseModel):
    """API representation of an additional language."""
    model_config = ConfigDict(extra="forbid")

    code: LanguageCode
    proficiency: CEFRLevel | None = None

class LearnerProfileSchema(BaseModel):
    """API representation of a learner profile."""
    model_config = ConfigDict(extra="forbid")

    native_languages: list[LanguageCode] = Field(default_factory=list)

    other_languages: list[KnownLanguageSchema] = Field(default_factory=list)

    czech_level: CEFRLevel | None = None

    learning_goals: list[str] = Field(default_factory=list)

    interests: list[str] = Field(default_factory=list)

    address_form: AddressForm | None = None

    def to_domain(self) -> LearnerProfile:
        """Convert the API schema into a domain object."""
        return LearnerProfile(
            native_languages=tuple(self.native_languages),
            other_languages=tuple(
                KnownLanguage(
                    code=language.code,
                    proficiency=language.proficiency,
                )
                for language in self.other_languages),
            czech_level=self.czech_level,
            learning_goals=tuple(self.learning_goals),
            interests=tuple(self.interests),
            address_form=self.address_form,
        )

    @classmethod
    def from_domain(cls, profile: LearnerProfile) -> "LearnerProfileSchema":
        """Convert a domain object into an API schema."""
        return cls(
            native_languages=list(profile.native_languages),
            other_languages=[
                KnownLanguageSchema(
                    code=language.code,
                    proficiency=language.proficiency,
                )
                for language in profile.other_languages
            ],
            czech_level=profile.czech_level,
            learning_goals=list(profile.learning_goals),
            interests=list(profile.interests),
            address_form=profile.address_form,
        )

class LearnerResponse(BaseModel):
    """Response containing a learner ID and profile."""
    learner_id: str
    profile: LearnerProfileSchema

class CreateSessionRequest(BaseModel):
    """Request to start a conversation."""
    model_config = ConfigDict(extra="forbid")

    learner_id : str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
    )

class SessionResponse(BaseModel):
    """Public representation of a conversation session."""

    session_id: str
    learner_id: str | None
    created_at: datetime
    ended_at: datetime | None
    is_active: bool

    @classmethod
    def from_domain(cls, session: ConversationSession) -> "SessionResponse":
        return cls(
            session_id=session.id,
            learner_id=session.learner_id,
            created_at=session.created_at,
            ended_at=session.ended_at,
            is_active=session.is_active,
        )

class ChatRequest(BaseModel):
    """Request containing a learner utterance."""
    model_config = ConfigDict(extra="forbid")

    utterance: str = Field(
        min_length=1,
        max_length=4000,
    )

class ChatResponse(BaseModel):
    """Public response from the tutor."""
    reply: str

class MessageResponse(BaseModel):
    """A message viable to the learner."""

    role: Literal["user", "assistant"]
    content: str


class ConversationHistoryResponse(BaseModel):
    """Conversation history visible to the learner."""
    session_id: str
    messages: list[MessageResponse]