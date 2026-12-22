from pydantic import BaseModel, Field


class StyleVariant(BaseModel):
    """One candidate translation style for the representative paragraph."""

    id: str = Field(
        min_length=1,
        description=(
            "Stable style identifier. Expected values: academic_accurate, "
            "simplified_educational, controlled_arabic, bilingual_gloss."
        ),
        examples=["controlled_arabic"],
    )
    name: str = Field(
        min_length=1,
        description="Human-readable style name shown during HITL style selection.",
        examples=["Controlled Arabic"],
    )
    description: str = Field(
        min_length=1,
        description="Short explanation of the tone, vocabulary, and constraints of this style.",
        examples=["Modern Standard Arabic with controlled vocabulary and consistent technical wording."],
    )
    translated_paragraph: str = Field(
        min_length=1,
        description=(
            "The representative source paragraph translated into this style. "
            "Used later as the style example for full-paper translation."
        ),
    )


class StyleVariantExtraction(BaseModel):
    """Structured LLM output containing all style samples for HITL #2."""

    source_paragraph: str = Field(
        description="The original representative paragraph selected from the paper.",
    )
    variants: list[StyleVariant] = Field(
        description="Exactly four distinct style translations of source_paragraph.",
        min_length=1,
    )
