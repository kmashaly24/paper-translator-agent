from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from graph.nodes import (
    extract_prerequisites,
    generate_style_variants,
    parse_and_extract_media,
    render_pdf_and_upload,
    translate_and_enrich,
)
from graph.state import TranslatorState
from helpers.runtime import Runtime


def build_graph(runtime: Runtime, checkpointer: Any):
    graph = StateGraph(TranslatorState)
    graph.add_node(
        "parse_and_extract_media",
        lambda state: parse_and_extract_media(state, runtime),
    )
    graph.add_node(
        "extract_prerequisites",
        lambda state: extract_prerequisites(state, runtime),
    )
    graph.add_node(
        "generate_style_variants",
        lambda state: generate_style_variants(state, runtime),
    )
    graph.add_node(
        "translate_and_enrich",
        lambda state: translate_and_enrich(state, runtime),
    )
    graph.add_node(
        "render_pdf_and_upload",
        lambda state: render_pdf_and_upload(state, runtime),
    )

    graph.add_edge(START, "parse_and_extract_media")
    graph.add_edge("parse_and_extract_media", "extract_prerequisites")
    graph.add_edge("extract_prerequisites", "generate_style_variants")
    graph.add_edge("generate_style_variants", "translate_and_enrich")
    graph.add_edge("translate_and_enrich", "render_pdf_and_upload")
    graph.add_edge("render_pdf_and_upload", END)
    return graph.compile(checkpointer=checkpointer)


def thread_config(job_id: str) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": job_id}}
