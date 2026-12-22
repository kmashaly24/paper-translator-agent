from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from helpers.config import Settings
from helpers.protocols import (
    JobStoreProtocol,
    PdfParserProtocol,
    PdfRendererProtocol,
    TranslatorLLMProtocol,
)
from models.job_model_factory import build_job_store
from stores.llm.LLMProviderFactory import LLMFactory
from stores.storage.StorageInterface import StorageProtocol
from controllers.ProcessController import TranslatorLLM
from utils.pdf_parser import PdfParser
from utils.pdf_renderer import PdfRenderer
from stores.storage.providers.S3StorageProvider import StorageClient


@dataclass
class Runtime:
    settings: Settings
    job_store: JobStoreProtocol
    storage: StorageProtocol
    llm: TranslatorLLMProtocol
    pdf_parser: PdfParserProtocol
    pdf_renderer: PdfRendererProtocol
    graph: Any | None = None


def build_runtime(
    settings: Settings,
    *,
    job_store: JobStoreProtocol | None = None,
    storage: StorageProtocol | None = None,
    llm: TranslatorLLMProtocol | None = None,
    pdf_parser: PdfParserProtocol | None = None,
    pdf_renderer: PdfRendererProtocol | None = None,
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
