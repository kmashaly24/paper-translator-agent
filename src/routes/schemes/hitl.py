from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, model_validator

PrereqId = Annotated[str, StringConstraints(max_length=128)]
CustomTerm = Annotated[str, StringConstraints(max_length=200)]


class PrerequisiteResumeRequest(BaseModel):
    """HITL #1 payload: the reader marks which extracted prerequisites they know."""

    known_ids: list[PrereqId] = Field(
        default_factory=list,
        max_length=200,
        description=(
            "Prerequisite ids the reader already understands. These terms will be "
            "translated without injected explanations."
        ),
        examples=[["gru", "dk"]],
    )
    unknown_ids: list[PrereqId] = Field(
        default_factory=list,
        max_length=200,
        description=(
            "Prerequisite ids the reader does not understand. The translator will "
            "inject a short grounded explanation at first mention."
        ),
        examples=[["infonce"]],
    )
    custom_unknown_terms: list[CustomTerm] = Field(
        default_factory=list,
        max_length=50,
        description=(
            "Optional extra terms the reader wants explained even if extraction missed them. "
            "Each term is treated as unknown."
        ),
        examples=[["RMSNorm"]],
    )

    @model_validator(mode="after")
    def validate_partition(self) -> "PrerequisiteResumeRequest":
        overlap = set(self.known_ids) & set(self.unknown_ids)
        if overlap:
            raise ValueError(f"IDs cannot be both known and unknown: {sorted(overlap)}")
        return self


class StyleResumeRequest(BaseModel):
    """HITL #2 payload: the reader selects one translation style."""

    style_id: str = Field(
        min_length=1,
        max_length=64,
        description=(
            "Identifier of the chosen style variant. Must match one of the ids "
            "returned in the style HITL payload."
        ),
        examples=["controlled_arabic"],
    )
