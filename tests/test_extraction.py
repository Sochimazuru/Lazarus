import json

from lazarus.extraction import extract_graph, parse_graph

SNIPPET = "Our model achieved 75% accuracy (vs target 90%) on Dataset Z."

REPLY = {
    "entities": [
        {"name": "Model X", "type": "Model", "description": "the authors' model"},
        {"name": "75% accuracy", "type": "Value", "description": "achieved accuracy"},
        {"name": "90% accuracy", "type": "Value", "description": "target accuracy"},
        {"name": "Dataset Z", "type": "Dataset", "description": ""},
    ],
    "relations": [
        {
            "source": "Model X",
            "relation": "achieved",
            "target": "75% accuracy",
            "evidence": "achieved 75% accuracy",
            "stated": True,
        },
        {
            "source": "Model X",
            "relation": "targeted",
            "target": "90% accuracy",
            "evidence": "vs target 90%",
            "stated": True,
        },
        {
            "source": "model x",
            "relation": "Evaluated On",
            "target": "Dataset Z",
            "evidence": "on Dataset Z",
            "stated": True,
        },
    ],
}


def test_extract_graph_identifies_metric_value(llm, fake_openrouter):
    fake_openrouter.replies.append(json.dumps(REPLY))
    entities, relations = extract_graph(SNIPPET, llm, "openai/gpt-5.4-nano")
    values = {e.name for e in entities if e.type == "Value"}
    assert "75% accuracy" in values
    assert ("Model X", "achieved", "75% accuracy") in {
        (r.source, r.relation, r.target) for r in relations
    }
    request = fake_openrouter.requests[0]
    assert request["response_format"] == {"type": "json_object"}
    assert SNIPPET in request["messages"][0]["content"]


def test_parse_graph_normalises_and_closes_graph():
    raw = (
        "```json\n"
        + json.dumps(
            {
                "entities": [{"name": "Model X", "type": "Robot"}],
                "relations": [
                    {
                        "source": "model x",
                        "relation": "Caused By",
                        "target": "Overfitting",
                        "evidence": "",
                        "stated": "yes",
                    },
                    {"source": "", "relation": "x", "target": "y"},
                ],
            }
        )
        + "\n```"
    )
    entities, relations = parse_graph(raw)
    assert {e.name: e.type for e in entities} == {"Model X": "Other", "Overfitting": "Other"}
    assert relations[0].relation == "caused_by"
    assert relations[0].source == "Model X"
    assert relations[0].stated is False  # only a literal true counts as author-stated
    assert len(relations) == 1


def test_parse_graph_tolerates_garbage():
    assert parse_graph("not json") == ([], [])


def test_extract_graph_rejects_cut_off_json(llm, fake_openrouter):
    import pytest

    from lazarus.extraction import ExtractionError, extract_graph

    fake_openrouter.replies.append('{"entities": [{"name": "SparseNet", "type": "Mod')
    with pytest.raises(ExtractionError):
        extract_graph("SparseNet missed its target.", llm, "openai/gpt-5.4-nano")


def test_numbers_missing_from_the_excerpt_are_not_stated():
    from lazarus.extraction import Relation, ground, is_grounded

    text = "SparseNet reached 68.4% top-1 accuracy, short of the 80% target."
    assert is_grounded("68.4% top-1 accuracy", text) and not is_grounded("71.2% top-1", text)
    edges = [
        Relation("SparseNet", "achieved", "68.4% top-1 accuracy", "", True),
        Relation("SparseNet", "achieved", "71.2% top-1 accuracy", "", True),
    ]
    assert [r.stated for r in ground(edges, text)] == [True, False]
