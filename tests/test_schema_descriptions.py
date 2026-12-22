from controllers.ProcessController import GeminiTranslationChunk, GlossaryEntry
from routes.schemes.hitl import PrerequisiteResumeRequest, StyleResumeRequest
from routes.schemes.jobs import JobStateResponse, UploadUrlRequest
from routes.schemes.prerequisites import PrerequisiteExtraction, PrerequisiteItem
from routes.schemes.styles import StyleVariant, StyleVariantExtraction


def _assert_described(model) -> None:
    schema = model.model_json_schema()
    properties = schema.get("properties") or {}
    assert properties, f"{model.__name__} has no properties"
    missing = [name for name, spec in properties.items() if not spec.get("description")]
    assert not missing, f"{model.__name__} missing descriptions: {missing}"


def test_core_schemas_include_field_descriptions() -> None:
    for model in (
        PrerequisiteItem,
        PrerequisiteExtraction,
        StyleVariant,
        StyleVariantExtraction,
        PrerequisiteResumeRequest,
        StyleResumeRequest,
        UploadUrlRequest,
        JobStateResponse,
        GlossaryEntry,
        GeminiTranslationChunk,
    ):
        _assert_described(model)
