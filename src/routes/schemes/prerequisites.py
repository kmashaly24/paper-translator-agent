from enum import Enum

from pydantic import BaseModel, Field


class PrerequisiteCategory(str, Enum):
    """Allowed specificity buckets for extracted paper prerequisites."""

    algorithm = "algorithm"
    loss_or_metric = "loss_or_metric"
    math_object = "math_object"
    notation = "notation"
    architecture = "architecture"
    domain_technique = "domain_technique"


class PrerequisiteItem(BaseModel):
    """One atomic, paper-specific concept the reader may need before translation."""

    id: str = Field(
        min_length=1,
        description=(
            "Stable machine identifier for this prerequisite, unique within the job. "
            "Use a short slug such as 'flashattention_2' or 'kl_divergence'."
        ),
        examples=["flashattention_2"],
    )
    name: str = Field(
        min_length=1,
        description=(
            "Canonical specific term from the paper. Never use umbrella labels such as "
            "Math, ML, Deep Learning, NLP, or Statistics."
        ),
        examples=["FlashAttention-2"],
    )
    category: PrerequisiteCategory = Field(
        description=(
            "Specificity bucket: algorithm, loss_or_metric, math_object, notation, "
            "architecture, or domain_technique."
        ),
        examples=["algorithm"],
    )
    evidence_quote: str = Field(
        min_length=1,
        description=(
            "Exact short snippet copied from the paper that proves this term appears "
            "and is needed to understand the surrounding passage."
        ),
        examples=["We replace the attention kernel with FlashAttention-2."],
    )
    why_needed: str = Field(
        min_length=1,
        description=(
            "One concrete sentence explaining why a reader must understand this exact "
            "term to follow the paper."
        ),
        examples=["The method section's runtime claims depend on FlashAttention-2."],
    )


class PrerequisiteExtraction(BaseModel):
    """Structured LLM output for the prerequisite-extraction step."""

    items: list[PrerequisiteItem] = Field(
        default_factory=list,
        description=(
            "Deduplicated list of atomic prerequisites extracted from the paper. "
            "Umbrella topics must be omitted."
        ),
    )
