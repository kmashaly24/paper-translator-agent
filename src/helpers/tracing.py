from __future__ import annotations

import logging
import os

from helpers.config import Settings

logger = logging.getLogger(__name__)


def configure_tracing(settings: Settings) -> bool:
    """Enable LangSmith tracing when an API key is configured."""
    enabled = bool(settings.langsmith_tracing and settings.langsmith_api_key)
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "true" if enabled else "false"
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project

    if settings.langsmith_api_key:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    if settings.langsmith_hide_inputs:
        os.environ["LANGSMITH_HIDE_INPUTS"] = "true"
    if settings.langsmith_hide_outputs:
        os.environ["LANGSMITH_HIDE_OUTPUTS"] = "true"

    if enabled:
        logger.info("LangSmith tracing enabled for project %s", settings.langsmith_project)
    else:
        logger.info("LangSmith tracing disabled; set LANGSMITH_API_KEY to enable it")
    return enabled
