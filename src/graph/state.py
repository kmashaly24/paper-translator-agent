from typing import Any, TypedDict


class TranslatorState(TypedDict, total=False):
    job_id: str
    source_key: str
    source_md: str
    source_md_key: str
    media: list[dict[str, Any]]
    figure_manifest: list[dict[str, Any]]
    table_manifest: list[dict[str, Any]]
    math_manifest: list[dict[str, Any]]
    sections: list[dict[str, Any]]
    representative_paragraph: str
    prerequisites: list[dict[str, Any]]
    known_ids: list[str]
    unknown_ids: list[str]
    custom_unknown_terms: list[str]
    unknown_prerequisites: list[dict[str, Any]]
    prerequisite_explanations: dict[str, str]
    explained_terms: list[str]
    style_variants: list[dict[str, Any]]
    selected_style_id: str
    selected_style: dict[str, Any]
    glossary: dict[str, str]
    translated_md: str
    translated_md_key: str
    qa_issues: list[dict[str, Any]]
    output_key: str
    stage: str
    progress: float
    error: str | None
