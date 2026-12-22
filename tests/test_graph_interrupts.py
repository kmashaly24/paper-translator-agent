from langgraph.types import Command

from graph.builder import build_graph, thread_config
from utils.checkpointer import build_checkpointer


def _interrupt_value(result):
    interrupts = result.get("__interrupt__") if isinstance(result, dict) else None
    if interrupts:
        first = interrupts[0]
        return getattr(first, "value", first)
    return None


def test_graph_pauses_and_resumes(runtime, fake_storage, fake_llm) -> None:
    graph = build_graph(runtime, build_checkpointer(runtime.settings))
    job_id = "jobgraph1"
    source_key = fake_storage.job_key(job_id, "source.pdf")
    fake_storage.upload(source_key, b"%PDF-1.4 fake", "application/pdf")
    runtime.job_store.create(job_id, source_key)

    first = graph.invoke(
        {"job_id": job_id, "source_key": source_key, "stage": "starting", "progress": 0.0},
        thread_config(job_id),
    )
    payload = _interrupt_value(first)
    assert payload["type"] == "prerequisites"
    names = [item["name"] for item in payload["items"]]
    assert "GRU" in names
    assert "Machine Learning" not in names
    assert fake_llm.extract_calls == 1

    second = graph.invoke(
        Command(
            resume={
                "known_ids": ["gru"],
                "unknown_ids": ["infonce", "dk"],
                "custom_unknown_terms": ["RMSNorm"],
            }
        ),
        thread_config(job_id),
    )
    style_payload = _interrupt_value(second)
    assert style_payload["type"] == "style"
    assert len(style_payload["variants"]) == 4
    assert fake_llm.style_calls == 1
    assert fake_llm.extract_calls == 1

    final = graph.invoke(
        Command(resume={"style_id": "controlled_arabic"}),
        thread_config(job_id),
    )
    assert final["stage"] == "completed"
    assert final["selected_style_id"] == "controlled_arabic"
    assert "InfoNCE Loss" in fake_llm.last_unknown
    assert "RMSNorm" in fake_llm.last_unknown
    assert fake_storage.exists(final["output_key"])
    snapshot = graph.get_state(thread_config(job_id))
    assert not snapshot.interrupts
