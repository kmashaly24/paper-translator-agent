import pytest

from helpers.config import Settings
from stores.llm.LLMProviderFactory import LLMFactory
from stores.llm.providers.GeminiProvider import GeminiProvider
from stores.llm.providers.OpenAIProvider import OpenAIProvider
from stores.llm.templates.translator import (
    render_prerequisite_extraction,
    render_style_variants,
    render_translate_section,
)


def test_prompt_templates_render_inputs() -> None:
    extraction = render_prerequisite_extraction("paper body", max_items=12)
    styles = render_style_variants("A long paragraph about GRU.", "ar")
    translation = render_translate_section(
        section="## Method",
        target_language="ar",
        style_id="controlled_arabic",
        style_name="Controlled Arabic",
        style_description="MSA",
        style_example="مثال",
        glossary={"GRU": "GRU"},
        unknown_prerequisites=[{"name": "InfoNCE Loss"}],
    )
    assert "paper body" in extraction
    assert "at most 12 items" in extraction
    assert "controlled_arabic" in styles
    assert "{{MATH_001}}" in translation
    assert "BLEU" in translation
    assert "## Method" in translation
    assert "GRU" in translation
    assert "NEVER output Chinese or CJK characters" in translation
    assert Settings().llm_temperature == 0.1


def test_factory_returns_gemini_and_openai_providers() -> None:
    gemini = LLMFactory.create(Settings(llm_provider="gemini", gemini_api_key="x"))
    openai = LLMFactory.create(
        Settings(
            llm_provider="openai",
            openai_api_key="ollama",
            openai_base_url="https://interested-geography-moderate-taylor.trycloudflare.com/v1",
            openai_model="gemma4:12b",
        )
    )
    assert isinstance(gemini, GeminiProvider)
    assert isinstance(openai, OpenAIProvider)
    assert openai.settings.openai_base_url.endswith("/v1")


def test_factory_rejects_unknown_provider() -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        LLMFactory.create(Settings(llm_provider="claude"))
