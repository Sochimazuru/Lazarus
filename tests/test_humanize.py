import re

from lazarus.humanize import humanize

RAW = (
    "As an AI model, I can say the AI model said the optimizer diverged [abcdef01:3]. "
    "It is important to note that state-of-the-art regularization reached 71.2% "
    "— not the 80% target [abcdef01:5] . overall, label noise hurt generalization."
)


def test_rewrites_style():
    out = humanize(RAW)
    assert out.startswith("I can say the evidence shows the optimiser diverged")
    assert ". Leading regularisation reached 71.2%, not the 80% target" in out
    assert "As an AI" not in out and "important to note" not in out and "—" not in out
    assert "[abcdef01:5]." in out  # stray space before the full stop removed
    assert "Overall" not in out and "Label noise hurt generalisation." in out


def test_numbers_and_citations_are_untouched():
    out = humanize(RAW)
    spans = re.compile(r"\[[0-9a-f]{8}:\d+\]|\d[\d.,]*%?")
    assert spans.findall(out) == spans.findall(RAW)


def test_preserves_case():
    assert humanize("OPTIMIZATION and Behavior.") == "OPTIMISATION and Behaviour."
