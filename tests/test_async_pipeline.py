import asyncio

from helpers.config import Settings
from routes.schemes.prerequisites import PrerequisiteItem
from stores.llm.providers.GeminiProvider import GeminiProvider
from utils.parallel import assign_prerequisites_to_sections, gather_indexed
from stores.storage.providers.S3StorageProvider import StorageClient


def test_section_prereqs_assign_each_term_once_to_first_occurrence() -> None:
    sections = [
        {"title": "Abstract", "markdown": "We study attention.", "skip_translation": False},
        {"title": "1 Introduction", "markdown": "A GRU encoder is used.", "skip_translation": False},
        {"title": "2 Method", "markdown": "The GRU is reused with InfoNCE Loss.", "skip_translation": False},
        {"title": "References", "markdown": "GRU appears again.", "skip_translation": True},
    ]
    unknown = [
        PrerequisiteItem(
            id="gru",
            name="GRU",
            category="architecture",
            evidence_quote="GRU encoder",
            why_needed="Architecture.",
        ),
        PrerequisiteItem(
            id="infonce",
            name="InfoNCE Loss",
            category="loss_or_metric",
            evidence_quote="InfoNCE Loss",
            why_needed="Objective.",
        ),
        PrerequisiteItem(
            id="missing",
            name="Unmentioned Term",
            category="domain_technique",
            evidence_quote="none",
            why_needed="Fallback.",
        ),
    ]
    assigned = assign_prerequisites_to_sections(sections, unknown)
    flat = [name for names in assigned.values() for name in names]
    assert sorted(flat) == ["GRU", "InfoNCE Loss", "Unmentioned Term"]
    assert assigned[1] == ["GRU", "Unmentioned Term"]
    assert assigned[2] == ["InfoNCE Loss"]
    assert 3 not in assigned


def test_parallel_translate_preserves_section_order() -> None:
    async def delayed(index: int) -> str:
        await asyncio.sleep(0.05 * (3 - index))
        return f"section-{index}"

    ordered = asyncio.run(
        gather_indexed([(index, lambda index=index: delayed(index)) for index in range(4)])
    )
    assert ordered == ["section-0", "section-1", "section-2", "section-3"]


def test_gemini_semaphore_enforces_max_concurrency() -> None:
    settings = Settings(
        gemini_api_key="test",
        gemini_max_concurrency=2,
        gemini_max_retries=1,
        job_store_backend="memory",
        checkpointer_backend="memory",
    )
    current = 0
    peak = 0

    class FakeAioModels:
        async def generate_content(self, **kwargs):
            nonlocal current, peak
            current += 1
            peak = max(peak, current)
            await asyncio.sleep(0.05)
            current -= 1

            class Response:
                text = "ok"

            return Response()

    class FakeAio:
        models = FakeAioModels()

    class FakeClient:
        aio = FakeAio()

    provider = GeminiProvider(settings, client=FakeClient())

    async def run() -> None:
        await asyncio.gather(*[provider.generate_text_async(f"prompt-{i}") for i in range(6)])

    asyncio.run(run())
    assert peak <= 2
    assert peak >= 1


def test_parallel_s3_batch_handles_partial_failures() -> None:
    settings = Settings(
        supabase_storage_endpoint="https://storage.test",
        supabase_storage_bucket="translator",
        job_store_backend="memory",
        checkpointer_backend="memory",
        storage_max_concurrency=2,
    )

    class PartialClient:
        def put_object(self, **kwargs):
            if kwargs["Key"].endswith("bad.png"):
                raise RuntimeError("upload failed")

        def get_object(self, **kwargs):
            if kwargs["Key"].endswith("missing.png"):
                raise RuntimeError("download failed")

            class Body:
                def read(self_inner):
                    return b"ok"

            return {"Body": Body()}

    storage = StorageClient(settings, client=PartialClient())
    upload = asyncio.run(
        storage.upload_files_parallel(
            [
                {"key": "jobs/abc/images/ok.png", "data": b"1", "content_type": "image/png"},
                {"key": "jobs/abc/images/bad.png", "data": b"2", "content_type": "image/png"},
            ]
        )
    )
    download = asyncio.run(
        storage.download_files_parallel(
            ["jobs/abc/images/ok.png", "jobs/abc/images/missing.png"]
        )
    )
    assert len(upload["succeeded"]) == 1
    assert len(upload["failed"]) == 1
    assert upload["failed"][0]["key"].endswith("bad.png")
    assert len(download["succeeded"]) == 1
    assert download["succeeded"][0]["data"] == b"ok"
    assert len(download["failed"]) == 1
