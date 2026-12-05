from collections.abc import Sequence
from openai import OpenAI

from czechtutor.config import Settings
from czechtutor.domain.models import Message

class OpenAICompatibleProvider:
    """LLM provider using an OpenAI-compatible API."""

    def __init__(self, settings: Settings, client: OpenAI | None = None) -> None:
        self.settings = settings
        self.client = (
            client
            if client is not None
            else OpenAI(
                api_key=self.settings.api_key,
                base_url=self.settings.base_url,
                timeout=settings.timeout_seconds
            )
        )
        self._owns_client = client is None

    def close(self) -> None:
        """Close the HTTP client owned by this provider."""

        if self._owns_client:
            self.client.close()

    def complete(self, messages: Sequence[Message]) -> str:
        response = self.client.chat.completions.create(
            model=self.settings.model,
            messages=[
                {
                    "role": message.role,
                    "content": message.content,
                }
                for message in messages
            ],
        )

        content = response.choices[0].message.content

        if not content or not content.strip():
            raise ValueError("The model returned an empty response.")

        return content.strip()