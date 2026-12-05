import hashlib
from contextlib import ExitStack
from dataclasses import dataclass, replace, field
from importlib.resources import files
from pathlib import Path
from typing import Any
from datetime import datetime

from czechtutor.adapters.llm.openai_compatible import OpenAICompatibleProvider
from czechtutor.adapters.storage.json_logger import JsonSessionLogger
from czechtutor.adapters.storage.memory import InMemoryConversationStore
from czechtutor.adapters.storage.session_memory import InMemorySessionStore
from czechtutor.application.conversation import ConversationService
from czechtutor.config import Settings
from czechtutor.services.detector import LLMLexicalDetector
from czechtutor.services.tutor import LLMTutor

from czechtutor.adapters.storage.learner_memory import InMemoryLearnerStore


DETECTOR_VERSION = "v3"
TUTOR_VERSION = "v3"


@dataclass(frozen=True)
class Application:
    """Configured CzechTutor application."""

    conversation: ConversationService
    metadata: dict[str, Any]

    _resources: ExitStack = field(
        default_factory=ExitStack,
        repr=False,
        compare=False,
    )

    def close(self) -> None:
        """Release resources owned by the application."""
        self._resources.close()

def load_prompt(name: str, version: str) -> str:
    """Load a versioned prompt from package resources."""
    filename = f"{name}_{version}.txt"

    return (
        files("czechtutor.prompts")
        .joinpath(filename)
        .read_text(encoding="utf-8")
    )

def prompt_metadata(
        instructions: str,
        version: str,
) -> dict[str, str]:
    """Record the exact version and content of a prompt."""
    fingerprint = hashlib.sha256(instructions.encode("utf-8")).hexdigest()[:12]

    return {
        "version": version,
        "hash": fingerprint,
        "instructions": instructions,
    }

def build_application(
        settings: Settings | None = None,
        log_directory: Path | None = None,
) -> Application:
    """Create and connect teh application components."""

    if settings is None:
        settings = Settings.from_env()

    if log_directory is None:
        date = datetime.now().astimezone().date().isoformat()
        log_directory = Path("logs") / "sessions" / date

    # Load prompts
    detector_instructions = load_prompt("detector", DETECTOR_VERSION)
    tutor_instructions = load_prompt("tutor", TUTOR_VERSION)

    # Load model settings
    detector_settings = replace(settings, model=settings.effective_detector_model)
    tutor_settings = replace(settings, model=settings.effective_tutor_model)

    with ExitStack() as resources:
        detector_llm = OpenAICompatibleProvider(detector_settings)
        tutor_llm = OpenAICompatibleProvider(tutor_settings)

        # Application components
        detector = LLMLexicalDetector(llm=detector_llm, instructions=detector_instructions)

        tutor = LLMTutor(llm=tutor_llm, instructions=tutor_instructions)

        # Storage adapter
        store = InMemoryConversationStore()
        logger = JsonSessionLogger(log_directory)

        learner_store = InMemoryLearnerStore()
        session_store = InMemorySessionStore()

        # Main application service
        conversation = ConversationService(
            detector=detector,
            tutor=tutor,
            store=store,
            logger=logger,
            learner_store=learner_store,
            session_store=session_store,
        )

        # Metadata for experimental logging
        metadata = {
            "model": (
                detector_settings.model if detector_settings.model == tutor_settings.model
                else "mixed"
            ),
            "models": {
                "detector": detector_settings.model,
                "tutor": tutor_settings.model,
            },
            "provider_url": settings.base_url,
            "prompts": {
                "detector": prompt_metadata(
                    detector_instructions,
                    DETECTOR_VERSION,
                ),
                "tutor": prompt_metadata(
                    tutor_instructions,
                    TUTOR_VERSION,
                ),
            },
        }

        return Application(conversation=conversation, metadata=metadata, _resources=resources.pop_all())
