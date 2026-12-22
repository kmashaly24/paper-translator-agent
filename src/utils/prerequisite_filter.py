from __future__ import annotations

import re
import unicodedata

from routes.schemes.prerequisites import PrerequisiteCategory, PrerequisiteItem

UMBRELLA_LABELS = {
    "math",
    "maths",
    "mathematics",
    "ml",
    "machine learning",
    "deep learning",
    "dl",
    "nlp",
    "natural language processing",
    "statistics",
    "statistical methods",
    "stats",
    "ai",
    "artificial intelligence",
    "linear algebra",
    "calculus",
    "probability",
    "probability theory",
    "computer science",
    "neural networks",
    "neural network",
    "optimization",
    "optimisation",
    "data science",
    "computer vision",
    "cv",
    "reinforcement learning",
    "rl",
    "supervised learning",
    "unsupervised learning",
    "transformers",
    "transformer",
    "programming",
    "python",
}

_GENERIC_SINGLE_WORDS = {
    "model",
    "models",
    "network",
    "networks",
    "algorithm",
    "algorithms",
    "loss",
    "metric",
    "metrics",
    "equation",
    "equations",
    "notation",
    "architecture",
    "training",
    "inference",
    "dataset",
    "datasets",
    "attention",
    "embedding",
    "embeddings",
    "layer",
    "layers",
}


def normalize_label(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "")
    text = text.replace("_", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def slugify(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "item"


def is_umbrella_label(name: str) -> bool:
    normalized = normalize_label(name)
    if not normalized:
        return True
    if normalized in UMBRELLA_LABELS:
        return True
    if normalized in _GENERIC_SINGLE_WORDS:
        return True
    tokens = normalized.split()
    if len(tokens) == 1 and tokens[0] in UMBRELLA_LABELS:
        return True
    return False


def filter_prerequisites(items: list[PrerequisiteItem] | list[dict]) -> list[PrerequisiteItem]:
    """Keep only specific, well-formed prerequisite items."""
    kept: list[PrerequisiteItem] = []
    seen_names: set[str] = set()
    seen_ids: set[str] = set()

    for raw in items:
        try:
            item = raw if isinstance(raw, PrerequisiteItem) else PrerequisiteItem.model_validate(raw)
        except Exception:
            continue

        name = item.name.strip()
        quote = item.evidence_quote.strip()
        why = item.why_needed.strip()
        if not name or not quote or not why:
            continue
        if is_umbrella_label(name):
            continue
        if item.category not in PrerequisiteCategory:
            continue

        normalized = normalize_label(name)
        if normalized in seen_names:
            continue

        item_id = item.id.strip() or slugify(name)
        if item_id in seen_ids:
            item_id = f"{item_id}_{len(seen_ids) + 1}"

        seen_names.add(normalized)
        seen_ids.add(item_id)
        kept.append(
            PrerequisiteItem(
                id=item_id,
                name=name,
                category=item.category,
                evidence_quote=quote,
                why_needed=why,
            )
        )
    return kept
