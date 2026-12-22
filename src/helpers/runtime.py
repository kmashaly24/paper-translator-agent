from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from helpers.config import Settings
from models.job_model_factory import build_job_store
from stores.llm.LLMProviderFactory import LLMFactory
from controllers.ProcessController import TranslatorLLM
from utils.pdf_parser import PdfParser
from utils.pdf_renderer import PdfRenderer
from stores.storage.providers.S3StorageProvider import StorageClient


@dataclass
class Runtime:
    settings: Settings
    job_store: Any
    storage: Any
    llm: Any
    pdf_parser: Any
    pdf_renderer: Any
    graph: Any | None = None


def build_runtime(
    settings: Settings,
    *,
    job_store: Any | None = None,
    storage: Any | None = None,
    llm: Any | None = None,
    pdf_parser: Any | None = None,
    pdf_renderer: Any | None = None,
) -> Runtime:
    store = job_store or build_job_store(settings)
    storage_client = storage or StorageClient(settings)
    llm_client = llm or TranslatorLLM(LLMFactory.create(settings), settings)
    parser = pdf_parser or PdfParser(settings, storage_client)
    renderer = pdf_renderer or PdfRenderer(settings, storage_client)
    return Runtime(
        settings=settings,
        job_store=store,
        storage=storage_client,
        llm=llm_client,
        pdf_parser=parser,
        pdf_renderer=renderer,
    )
