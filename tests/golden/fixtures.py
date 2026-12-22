"""Deterministic fixtures shared by the golden characterization tests."""

from __future__ import annotations

import base64
import json
import re
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from models.JobModel import JobStore
from stores.llm.LLMInterface import LLMProvider
from utils.pdf_parser import normalize_remote_parse
from utils.pdf_renderer import PdfRenderer

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


LONG_PARAGRAPHS = [
    (
        "Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural "
        "networks in particular, have been firmly established as state of the art approaches in "
        "sequence modeling and transduction problems such as language modeling and machine "
        "translation [35, 2, 5]. We train a GRU encoder with InfoNCE Loss."
    ),
    (
        "Recurrent models typically factor computation along the symbol positions of the input and "
        "output sequences. Aligning the positions to steps in computation time, they generate a "
        "sequence of hidden states ht, as a function of the previous hidden state ht-1 and the "
        "input for position t. This inherently sequential nature precludes parallelization."
    ),
    (
        "Attention mechanisms have become an integral part of compelling sequence modeling and "
        "transduction models in various tasks, allowing modeling of dependencies without regard to "
        "their distance in the input or output sequences [2, 19]. The Transformer reaches 28.4 BLEU "
        "on WMT 2014 after 3.5 days on eight GPUs using tensor2tensor, compared with ConvS2S."
    ),
    (
        "In this work we propose the Transformer, a model architecture eschewing recurrence and "
        "instead relying entirely on an attention mechanism to draw global dependencies between "
        "input and output. Scaled Dot-Product Attention divides by √d_k before the softmax, and "
        "masked logits are set to −∞. See https://github.com/tensorflow/tensor2tensor or mail "
        "avaswani@google.com for details. CJK_TRIGGER"
    ),
]


def docling_items_payload() -> dict[str, Any]:
    """A structured Docling-style response exercising every item type."""
    return {
        "options_used": {"do_ocr": False, "do_formula_enrichment": True, "do_table_structure": True},
        "items": [
            {"type": "page_header", "text": "Provided proper attribution is provided"},
            {"type": "text", "text": "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023"},
            {"type": "heading", "text": "Attention Is All You Need", "level": 1},
            {"type": "text", "text": "Ashish Vaswani Google Brain avaswani@google.com"},
            {"type": "heading", "text": "Abstract", "level": 2},
            {
                "type": "text",
                "text": (
                    "The dominant sequence transduction models are based on complex recurrent "
                    "networks. Our model achieves 28.4 BLEU on the WMT 2014 English-to-German task "
                    "and 41.8 on English-to-French after 3.5 days, with dropout 1.0 · 10^-2."
                ),
            },
            {"type": "heading", "text": "1 Introduction", "level": 2},
            *({"type": "text", "text": paragraph, "page": 2} for paragraph in LONG_PARAGRAPHS),
            {
                "type": "figure",
                "caption": "Figure 1: The Transformer - model architecture.",
                "page": 3,
                "image_base64": b64(b"PNG-figure-1"),
            },
            {"type": "caption", "text": "Figure 1: The Transformer - model architecture."},
            {"type": "text", "text": "As shown in Figure 1, the encoder maps inputs.", "page": 3},
            {"type": "page_footer", "text": "3"},
            {"type": "text", "text": "4"},
            {"type": "heading", "text": "2 Model", "level": 2},
            {"type": "heading", "text": "2.1 Attention", "level": 3},
            {"type": "text", "text": "We compute the attention function on a set of queries.", "page": 4},
            {
                "type": "formula",
                "latex": r"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(\frac{QK^T}{\sqrt{d_k}})V",
                "display": True,
                "page": 4,
                "image_base64": b64(b"PNG-math-1"),
                "image_name": "math_001.png",
            },
            {"type": "text", "text": "where k < n and the CJK caption appears.", "page": 4},
            {
                "type": "table",
                "caption": "Table 1: Maximum path lengths & complexity.",
                "html": "<table><tr><th>Layer</th><th>Complexity</th></tr><tr><td>Self-Attention</td><td>O(n^2 d)</td></tr></table>",
                "page": 5,
                "image_base64": b64(b"PNG-table-1"),
            },
            {
                "type": "table",
                "caption": "Table 2: BLEU scores (CJK test).",
                "html": "<table><tr><td>28.4</td><td>41.8</td></tr></table>",
                "page": 8,
            },
            {"type": "heading", "text": "References", "level": 2},
            {"type": "text", "text": "- Jimmy Lei Ba, Jamie Ryan Kiros. Layer normalization. arXiv:1607.06450, 2016."},
            {"type": "text", "text": "- Dzmitry Bahdanau et al. Neural machine translation."},
            {"type": "heading", "text": "Attention Visualizations Input-Input Layer5", "level": 2},
            {"type": "figure", "page": 13, "image_base64": b64(b"PNG-figure-2")},
            {
                "type": "figure",
                "caption": "Figure 3: An example of the attention mechanism.",
                "page": 13,
                "image_base64": b64(b"PNG-figure-3"),
            },
        ],
    }


def docling_markdown_payload() -> dict[str, Any]:
    """Markdown-only fallback response (no ``items``), incl. pictures/tables collections."""
    return {
        "document": {
            "md_content": (
                "# Paper Title\n\n"
                "Intro text with inline figure ![arch](data:image/png;base64,"
                + b64(b"PNG-inline")
                + ")\n\n"
                "<table><tr><td>28.4</td></tr></table>\n\n"
                "Display math $$E = mc^2$$ and \\[a^2 + b^2 = c^2\\].\n\n"
                "## References\n\n- First reference.\n- Second reference.\n\n"
                "## Appendix A\n\nExtra material.\n"
            )
        },
        "pictures": [
            {"caption": "Figure 9: Extra picture.", "page": 9, "image_base64": b64(b"PNG-picture")},
            {"caption": "Figure 10: Not an image."},
        ],
        "tables": [
            {"caption": "Table 7: Extra table.", "page": 10, "html": "<table><tr><td>x</td></tr></table>",
             "image_base64": b64(b"PNG-extra-table")},
        ],
    }


class FixtureExtractor:
    """Stands in for RemoteDoclingClient without network access."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def extract(self, pdf_path: Path, image_dir: Path) -> dict[str, Any]:
        assert pdf_path.read_bytes().startswith(b"%PDF")
        mapped = normalize_remote_parse(json.loads(json.dumps(self.payload)), image_dir)
        mapped["options_used"] = self.payload.get("options_used") or {}
        return mapped


class CapturingRenderer(PdfRenderer):
    """Real renderer pipeline; returns the final HTML instead of launching Chromium."""

    def _html_to_pdf(self, html_path: Path) -> bytes:
        return html_path.read_bytes()


class RecordingJobStore(JobStore):
    """In-memory store that records the distinct observable job states."""

    def __init__(self) -> None:
        super().__init__()
        self.states: list[tuple[str, str, float, str | None]] = []

    def _observe(self, job_id: str) -> None:
        record = self._jobs[job_id]
        hitl_type = (record.hitl or {}).get("type") if record.hitl else None
        state = (record.status, record.stage, round(float(record.progress), 4), hitl_type)
        if not self.states or self.states[-1] != state:
            self.states.append(state)

    def create(self, job_id, source_key, storage_bucket=""):
        record = super().create(job_id, source_key, storage_bucket)
        with self._lock:
            self._observe(job_id)
        return record

    def update(self, job_id, **fields):
        record = super().update(job_id, **fields)
        with self._lock:
            self._observe(job_id)
        return record


_ID_LINE_RE = re.compile(r"^id=(\S+)$", re.MULTILINE)
_NAME_LINE_RE = re.compile(r"^name=(.+)$", re.MULTILINE)
_DESC_LINE_RE = re.compile(r"^description=(.+)$", re.MULTILINE)
_PLACEHOLDER_LINE_RE = re.compile(r"^\s*\{\{(FIG|TABLE|MATH)_\d{3}\}\}\s*$")


def _fake_translate_line(line: str) -> str:
    if not line.strip() or _PLACEHOLDER_LINE_RE.match(line):
        return line
    if line.startswith("#"):
        hashes, _, title = line.partition(" ")
        return f"{hashes} [ar] {title}"
    return f"[ar] {line}"


class StubProvider(LLMProvider):
    """Deterministic LLM provider. Records every call for prompt-parity snapshots."""

    name = "stub"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _record(self, kind: str, prompt: str, **meta: Any) -> None:
        with self._lock:
            self.calls.append({"kind": kind, "prompt": prompt, **meta})

    def generate_text(self, prompt: str, *, quality: bool = False, temperature: float = 0.2) -> str:
        self._record("text", prompt, quality=quality, temperature=temperature)
        caption = prompt.rsplit("\n", 1)[-1]
        if "CJK" in caption and temperature != 0.0:
            return f"中文 {caption}"
        return f"ترجمة الشرح: {caption}"

    def generate_structured(
        self,
        prompt: str,
        schema: type[BaseModel],
        *,
        quality: bool = False,
        temperature: float = 0.1,
    ):
        self._record("structured", prompt, schema=schema.__name__, quality=quality, temperature=temperature)
        name = schema.__name__
        if name == "PrerequisiteExtraction":
            return schema.model_validate(
                {
                    "items": [
                        {"id": "gru", "name": "GRU", "category": "architecture",
                         "evidence_quote": "We train a GRU encoder", "why_needed": "Encoder is a GRU."},
                        {"id": "infonce", "name": "InfoNCE Loss", "category": "loss_or_metric",
                         "evidence_quote": "with InfoNCE Loss", "why_needed": "Training objective."},
                        {"id": "dk", "name": "d_k", "category": "notation",
                         "evidence_quote": "divides by √d_k", "why_needed": "Scaling factor."},
                        {"id": "ml", "name": "Machine Learning", "category": "domain_technique",
                         "evidence_quote": "sequence modeling", "why_needed": "Umbrella; must be dropped."},
                        {"id": "sdpa", "name": "Scaled Dot-Product Attention", "category": "algorithm",
                         "evidence_quote": "Scaled Dot-Product Attention divides", "why_needed": "Core op."},
                    ]
                }
            )
        if name == "StyleVariant":
            style_id = _ID_LINE_RE.search(prompt).group(1)
            paragraph = prompt.split("Paragraph:\n", 1)[1]
            return schema.model_validate(
                {
                    "id": style_id,
                    "name": _NAME_LINE_RE.search(prompt).group(1),
                    "description": _DESC_LINE_RE.search(prompt).group(1),
                    "translated_paragraph": f"[{style_id}] ترجمة: {paragraph[:60]}",
                }
            )
        if name == "FrozenGlossaryExtraction":
            return schema.model_validate(
                {
                    "entries": [
                        {"source": "Transformer", "target": "المحوّل"},
                        {"source": "attention", "target": "الانتباه"},
                        {"source": "Transformer", "target": "duplicate-ignored"},
                        {"source": "", "target": "empty-ignored"},
                    ]
                }
            )
        if name == "GeminiTranslationChunk":
            section = prompt.split("Section:\n", 1)[1]
            lines = [_fake_translate_line(line) for line in section.split("\n")]
            translated = "\n".join(lines)
            if "CJK_TRIGGER" in section and "STRICT ARABIC-ONLY REMINDER" not in prompt:
                translated += "\n中文泄漏"
            if "Introduction" in section:
                translated += "\n[Image Placeholder: invented figure]\nSee {{TABLE_001}} inline."
            return schema.model_validate(
                {
                    "translated_markdown": translated,
                    "glossary_entries": [{"source": "Transformer", "target": "المحوّل"}],
                }
            )
        if name == "PrerequisiteExplanationBatch":
            items = json.loads(prompt.split("Items:\n", 1)[1])
            return schema.model_validate(
                {
                    "items": [
                        {"term": item["name"], "explanation_ar": f"شرح {item['name']} المبسط."}
                        for item in items
                        if item["name"] != "InfoNCE Loss"
                    ]
                }
            )
        raise AssertionError(f"Unexpected schema {name}")
