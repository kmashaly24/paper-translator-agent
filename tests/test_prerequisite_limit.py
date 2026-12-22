from helpers.config import Settings
from routes.schemes.prerequisites import PrerequisiteExtraction, PrerequisiteItem
from controllers.ProcessController import TranslatorLLM


class _StubProvider:
    def generate_structured(self, prompt, schema, **kwargs):
        assert "at most 3 items" in prompt
        items = [
            PrerequisiteItem(
                id=f"term_{index}",
                name=f"SpecificTerm{index}",
                category="algorithm",
                evidence_quote=f"quote {index}",
                why_needed=f"Needed for step {index}.",
            )
            for index in range(1, 6)
        ]
        return PrerequisiteExtraction(items=items)

    def generate_text(self, prompt, **kwargs):
        return ""


def test_extract_prerequisites_respects_max_items() -> None:
    llm = TranslatorLLM(_StubProvider(), Settings(prerequisite_max_items=3))
    items = llm.extract_prerequisites("paper text")
    assert len(items) == 3
    assert [item.name for item in items] == ["SpecificTerm1", "SpecificTerm2", "SpecificTerm3"]
