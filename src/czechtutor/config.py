import os
from dataclasses import dataclass

from dotenv import load_dotenv

@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str = "mini"
    base_url: str = "https://llm.ai.e-infra.cz/v1"
    timeout_seconds: float = 90.0
    detector_model: str | None = None
    tutor_model: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()

        api_key = (
            os.getenv("LLM_API_KEY")
            or os.getenv("E_INFRA_API_TOKEN")
        )

        if not api_key:
            raise ValueError("Missing LLM_API_KEY or E_INFRA_API_TOKEN")
        return cls(
            api_key=api_key,
            model=os.getenv("CZECHTUTOR_MODEL", "mini"),
            base_url=os.getenv(
                "LLM_BASE_URL",
                "https://llm.ai.e-infra.cz/v1/",
            ),
            detector_model=os.getenv("CZECHTUTOR_DETECTOR_MODEL"),
            tutor_model=os.getenv("CZECHTUTOR_TUTOR_MODEL"),
        )

    @property
    def effective_detector_model(self) -> str:
        return self.detector_model or self.model

    @property
    def effective_tutor_model(self) -> str:
        return self.tutor_model or self.model