import csv
import json
from types import SimpleNamespace

import pytest

from insurance_poc.conversation import Intent, IntentResult
from insurance_poc.evaluation import PRIVATE
from insurance_poc.providers.llm import LangChainLLM
from insurance_poc.rag.requirements import SearchRequirements

CONFLICT = "Find policies with term greater than 30 years and less than 20 years"


def transport(app, monkeypatch, classification, *, provider="gemini", rewrite=None):
    adapter = LangChainLLM.__new__(LangChainLLM)
    adapter.provider = provider
    adapter.client = SimpleNamespace(with_structured_output=lambda schema, **_: schema)

    calls = []

    def reply(schema, _, payload):
        calls.append(schema)
        if schema is IntentResult:
            return classification
        if schema is SearchRequirements and rewrite:
            return rewrite(payload)
        return {"parsed": schema.model_validate(payload["deterministic"])}

    monkeypatch.setattr(adapter, "_invoke", reply)
    monkeypatch.setattr(app.orchestrator, "model", adapter)
    return calls


def test_wrong_valid_provider_intent_cannot_hide_exact_conflict(app, onboard, monkeypatch):
    transport(app, monkeypatch, {"parsed": IntentResult(intent=Intent.OUT_OF_SCOPE)})
    assert "cannot be greater than 30 years" in onboard(CONFLICT).text
    assert "pure-term" in onboard("pure_term").text
    assert len(onboard("Between 20 and 40 years inclusive.").policy_ids) == 4


def test_malformed_provider_envelope_cannot_hide_exact_conflict(app, onboard, monkeypatch):
    calls = transport(app, monkeypatch, ["malformed synthetic provider envelope"])
    assert "cannot be greater than 30 years" in onboard(CONFLICT).text
    assert app.session.clarification
    assert calls == []
    onboard("pure_term")
    assert len(onboard("Between 20 and 40 years inclusive.").policy_ids) == 4
    reply = onboard("Compare the first two policies")
    assert reply.intent == Intent.POLICY_COMPARISON
    assert len(reply.policy_ids) == 2 and IntentResult in calls


@pytest.mark.parametrize(
    "fragment",
    [
        "Between 20 and 40 years inclusive.",
        "Term between 20 and 40 years.",
        "At least 20 years and at most 40 years.",
        "Exactly 25 years.",
    ],
)
def test_unscoped_range_gets_targeted_prompt_without_search(app, onboard, monkeypatch, fragment):
    transport(app, monkeypatch, {"parsed": IntentResult(intent=Intent.OUT_OF_SCOPE)})
    reply = onboard(fragment)
    assert "policy duration" in reply.text
    assert not reply.policy_ids
    assert app.session.requirements is None


def test_unrelated_show_request_cannot_discard_pending_conflict(app, onboard):
    onboard(CONFLICT)
    assert "policy duration" in onboard("Show me the weather").text
    assert app.session.clarification
    assert "pure-term" in onboard("pure_term").text


@pytest.mark.parametrize("provider", ["ollama", "gemini"])
@pytest.mark.parametrize(
    "classification",
    [
        {"parsed": IntentResult(intent=Intent.POLICY_COMPARISON)},
        {"parsed": IntentResult(intent=Intent.GENERAL_INSURANCE_QUESTION)},
        {"parsed": None, "parsing_error": "unknown_intent"},
        {"parsed": {"intent": "routed_to_unknown"}},
        {"parsed": {}},
        ["bad envelope"],
    ],
)
def test_provider_envelopes_preserve_locally_selected_ordinal_action(
    app,
    onboard,
    monkeypatch,
    provider,
    classification,
):
    calls = transport(app, monkeypatch, classification, provider=provider)
    found = onboard("Find a 40-year pure term policy with minimum 1 crore coverage")
    assert len(found.policy_ids) == 2 and IntentResult not in calls
    comparison = onboard("Compare the first two policies")
    detail = onboard("Show me the grace period of the second policy")
    assert comparison.policy_ids == found.policy_ids
    assert detail.policy_ids == found.policy_ids[1:]
    assert calls.count(IntentResult) == 2


@pytest.mark.parametrize(
    "rewrite_kind",
    ["missing_operators", "wrong_operators", "wrong_label", "malformed"],
)
def test_rewrite_cannot_change_a_resolved_draft(app, onboard, monkeypatch, rewrite_kind):
    def rewrite(payload):
        constraints = payload["constraints"]
        assert constraints["term_operator"] == "gt"
        if rewrite_kind == "missing_operators":
            data = {key: value for key, value in constraints.items() if key != "term_operator"}
        elif rewrite_kind == "wrong_operators":
            data = {**constraints, "term_operator": "gte"}
        elif rewrite_kind == "wrong_label":
            return {"parsed": {**constraints, "intent": "GENERAL_INSURANCE_QUESTION"}}
        else:
            return {"parsed": None, "parsing_error": "invalid_synthetic_format"}
        return {"parsed": SearchRequirements.model_validate(data)}

    transport(app, monkeypatch, {"parsed": None}, rewrite=rewrite)
    onboard("Find Silverline Shield Insurance policies with term > 30 years and < 20 years")
    assert "pure-term" in onboard("pure_term").text
    reply = onboard("Greater than 30 years.")
    assert reply.policy_ids == ("SSI-PURE-102",)
    assert app.session.requirements.term_operator == "gt"
    assert app.session.clarification is None


@pytest.mark.parametrize(
    ("correction", "minimum", "maximum"),
    [
        ("Between 20 and 40 years inclusive.", 20, 40),
        ("Term between 20 and 40 years.", 20, 40),
        ("At least 20 years and at most 40 years.", 20, 40),
        ("Exactly 25 years.", 25, 25),
        ("Less than 40 years.", 1, 39),
    ],
)
def test_clarification_variants_match_independent_manifest(
    app,
    onboard,
    config,
    correction,
    minimum,
    maximum,
):
    with config.dataset.path.open(encoding="utf-8-sig", newline="") as source:
        expected = {
            row["doc_id"]
            for row in csv.DictReader(source)
            if row["insurer_code"] == "SSI"
            and row["policy_type"] == "pure_term"
            and minimum <= int(row["term_years"]) <= maximum
        }
    onboard("Find Silverline Shield Insurance with term > 30 years and < 20 years")
    onboard("pure_term")
    reply = onboard(correction)
    assert set(reply.policy_ids) == expected
    assert ("No matching policies" in reply.text) == (not expected)
    assert app.session.clarification is None


def test_short_prose_and_followup_cannot_authorize_pending_retrieval(app, onboard):
    onboard(CONFLICT)
    for message in (
        "Exactly 25 years ago I moved",
        "Compare pure term and endowment",
        "My neighbor has pure term insurance",
    ):
        reply = onboard(message)
        assert not reply.policy_ids and "policy duration" in reply.text
        assert app.session.clarification.valid.policy_type is None


def test_turn_trace_joins_safe_routing_validation_and_retrieval(onboard, caplog):
    onboard(CONFLICT)
    onboard("pure_term")
    onboard("Between 20 and 40 years inclusive.")
    prefix = "execution_trace "
    lines = [
        record.getMessage().removeprefix(prefix)
        for record in caplog.records
        if record.getMessage().startswith(prefix)
    ]
    assert lines and not any(
        token in "\n".join(lines).casefold() for token in (*PRIVATE, CONFLICT.casefold())
    )
    events = [json.loads(line) for line in lines]
    endings = [event for event in events if event["event"] == "turn_end"]
    assert [event["pending"] for event in endings[-3:]] == [True, True, False]
    retrieval = [item for item in events if item["event"] == "retrieval"]
    assert len(retrieval) == 1 and retrieval[0]["eligible"] == 4
    assert retrieval[0]["correlation"] == endings[-1]["correlation"]
    assert any(e.get("operators") == {"term_years": ["gt", "lt"]} for e in events)
