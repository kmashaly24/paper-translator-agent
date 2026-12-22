from __future__ import annotations

import re

PROTECTED_TERMS = (
    "TFLOPS",
    "FLOPs",
    "FLOPS",
    "BLEU",
    "GPUs",
    "GPU",
    "RNNs",
    "RNN",
    "WMT 2014",
    "WMT2014",
    "tensor2tensor",
    "ConvS2S",
)

CORRUPTION_MAP = {
    "GPS": "GPUs",
    "2014MT": "WMT 2014",
    "2014 MT": "WMT 2014",
    "MT 2014": "WMT 2014",
    "2tensortensor": "tensor2tensor",
    "tensor2tensor2": "tensor2tensor",
    "2SConvS": "ConvS2S",
    "ConvS2S2": "ConvS2S",
}


def preserve_technical_terms(source: str, translated: str) -> str:
    """Restore protected acronyms that the translator corrupted or dropped."""
    source_text = source or ""
    text = translated or ""
    source_upper = source_text.upper()

    if "GPU" in source_upper:
        text = re.sub(r"\bGPS\b", "GPUs" if "GPUS" in source_upper else "GPU", text)

    for broken, restored in CORRUPTION_MAP.items():
        if restored.lower() in source_text.lower() or restored in {"GPUs", "WMT 2014"}:
            pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(broken)}(?![A-Za-z0-9])")
            text = pattern.sub(restored, text)

    if re.search(r"WMT\s*2014", source_text, re.IGNORECASE):
        text = re.sub(r"\b2014\s*MT\b", "WMT 2014", text)
        text = re.sub(r"\bMT\s*2014\b", "WMT 2014", text)
        if "WMT 2014" not in text and "WMT2014" not in text and "WMT" not in text:
            text = f"{text.rstrip()} (WMT 2014)"

    for term in PROTECTED_TERMS:
        if term.lower() not in source_text.lower():
            continue
        if term.lower() in text.lower():
            continue
        # Keep the original Latin acronym visible when the model omitted it.
        text = f"{text.rstrip()} ({term})"
    return text
