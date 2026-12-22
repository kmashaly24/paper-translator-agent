from helpers.config import Settings
from stores.llm.LLMInterface import LLMProvider
from stores.llm.providers.GeminiProvider import GeminiProvider
from stores.llm.providers.OpenAIProvider import OpenAIProvider


class LLMFactory:
    """Create the configured LLM provider behind the shared abstraction."""

    @staticmethod
    def create(settings: Settings) -> LLMProvider:
        provider = (settings.llm_provider or "gemini").strip().lower()
        if provider == "gemini":
            return GeminiProvider(settings)
        if provider == "openai":
            return OpenAIProvider(settings)
        raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
