"""API contract (OpenAPI) and LangGraph topology parity."""

from __future__ import annotations

from tests.golden.snapshot import assert_snapshot, to_json


def test_openapi_contract(client) -> None:
    assert_snapshot("openapi.json", to_json(client.app.openapi()))


def test_graph_topology(client) -> None:
    graph = client.app.state.runtime.graph
    assert_snapshot("graph_topology.mmd", graph.get_graph().draw_mermaid())
