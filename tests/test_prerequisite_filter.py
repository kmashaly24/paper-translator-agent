from routes.schemes.prerequisites import PrerequisiteItem
from utils.prerequisite_filter import filter_prerequisites, is_umbrella_label


def test_rejects_umbrella_topics() -> None:
    for label in ["Math", "ML", "Deep Learning", "NLP", "Statistics", "Machine Learning"]:
        assert is_umbrella_label(label)


def test_keeps_specific_terms() -> None:
    items = [
        PrerequisiteItem(
            id="lora",
            name="LoRA",
            category="algorithm",
            evidence_quote="We apply LoRA adapters",
            why_needed="The paper fine-tunes with LoRA.",
        ),
        PrerequisiteItem(
            id="math",
            name="Math",
            category="math_object",
            evidence_quote="the loss",
            why_needed="Too broad.",
        ),
        {
            "id": "kl",
            "name": "KL Divergence",
            "category": "loss_or_metric",
            "evidence_quote": "minimize KL Divergence",
            "why_needed": "The objective uses KL Divergence.",
        },
        {
            "id": "bad",
            "name": "Jensen's Inequality",
            "category": "math_object",
            "evidence_quote": "",
            "why_needed": "Missing quote should be rejected.",
        },
    ]
    kept = filter_prerequisites(items)
    names = [item.name for item in kept]
    assert names == ["LoRA", "KL Divergence"]
