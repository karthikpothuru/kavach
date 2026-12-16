import json

import pytest
from langchain_core.documents import Document

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.config import VectorStore
from insurance_poc.evaluation import CITATION, PROFILE
from insurance_poc.providers.vector_store import Filter, Hit, create_repository
from insurance_poc.rag.requirements import SearchRequirements, extract_requirements

QUERY = "Silverline Shield Insurance with term greater than 20 years"
STRICT_IDS = {"SSI-PURE-102", "SSI-ENDO-101", "SSI-WHOL-105"}


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_silverline_strict_term_excludes_twenty_year_policies(config, backend):
    config.vector_store.provider = backend
    app = initialize_application(config, offline=True)
    try:
        sid = app.create_session()
        app.process_message(Message(session_id=sid, text=PROFILE))
        reply = app.process_message(Message(session_id=sid, text=QUERY))
        assert set(reply.policy_ids) == STRICT_IDS
        assert reply.user_display_text == QUERY
    finally:
        app.close_application()


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_every_numeric_filter_preselects_below_equal_and_above_values(backend):
    repository = create_repository(VectorStore(provider=backend), 2)
    attributes = (
        "term_years",
        "sum_assured_inr",
        "grace_days",
        "freelook_days",
        "waiting_period_days",
    )
    documents = [
        Document(
            id=str(n), page_content=f"Synthetic policy {n}", metadata=dict.fromkeys(attributes, n)
        )
        for n in (19, 20, 21)
    ]
    repository.initialize()
    try:
        repository.add_documents(documents, [[1, 0], [1, 0], [0, 1]])
        for field in attributes:
            for op, expected in (
                ("eq", {"20"}),
                ("gt", {"21"}),
                ("gte", {"20", "21"}),
                ("lt", {"19"}),
                ("lte", {"19", "20"}),
            ):
                clause = Filter(field=field, operator=op, value=20)
                hits = repository.search_with_filters([1, 0], len(expected), (clause,))
                assert {hit.document.id for hit in hits} == expected, (backend, field, op)
    finally:
        repository.close()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("term more than 20 years", [("term_years", "gt", 20)]),
        ("term above 20 years", [("term_years", "gt", 20)]),
        ("term over 20 years", [("term_years", "gt", 20)]),
        ("term greater than or equal to 20 years", [("term_years", "gte", 20)]),
        ("term minimum of 20 years", [("term_years", "gte", 20)]),
        ("term below 20 years", [("term_years", "lt", 20)]),
        ("term under 20 years", [("term_years", "lt", 20)]),
        ("term less than or equal to 20 years", [("term_years", "lte", 20)]),
        ("term maximum of 20 years", [("term_years", "lte", 20)]),
        ("term equal to 20 years", [("term_years", "eq", 20)]),
        ("term between 20 and 25 years", [("term_years", "gte", 20), ("term_years", "lte", 25)]),
        (
            "term between 20 and 25 years inclusive",
            [("term_years", "gte", 20), ("term_years", "lte", 25)],
        ),
        (
            "term between 20 and 25 years exclusive",
            [("term_years", "gt", 20), ("term_years", "lt", 25)],
        ),
        ("term > 20 years and ≤ 40 years", [("term_years", "gt", 20), ("term_years", "lte", 40)]),
        (
            "term greater than 20 and at most 40 years",
            [("term_years", "gt", 20), ("term_years", "lte", 40)],
        ),
        ("term >20 and <=40 years", [("term_years", "gt", 20), ("term_years", "lte", 40)]),
        ("coverage at least 25 lakh", [("sum_assured_inr", "gte", 2_500_000)]),
        ("coverage must be less than INR 1 crore", [("sum_assured_inr", "lt", 10_000_000)]),
        (
            "coverage exactly 2500000 rupees",
            [("sum_assured_inr", "eq", 2_500_000)],
        ),
        ("grace period ≥ 15 days", [("grace_days", "gte", 15)]),
        (
            "free-look period between 15 and 30 days exclusive",
            [("freelook_days", "gt", 15), ("freelook_days", "lt", 30)],
        ),
        ("waiting period below 60 days", [("waiting_period_days", "lt", 60)]),
    ],
)
def test_comparison_phrases_and_units(query, expected):
    requirements = extract_requirements(query, None, {})
    assert [(f.field, f.operator, f.value) for f in requirements.filters()] == expected


@pytest.mark.parametrize(
    "query",
    [
        "term > 20 years and term < 21 years",
        "term between 25 and 20 years",
        "term around 20 years and exactly 20 years",
        "term > 20 years or < 25 years",
        "term > 20 years or term < 40 years",
        "term not equal to 20 years",
        "term != 20 years",
        "term 20 to 25 years",
        "waiting period greater than 20 years",
        "term > 20 years and waiting period > 30",
        "term > 20 years and term < 25 days",
        "term > 20.5 years",
    ],
)
def test_ambiguous_comparison_requests_clarification(onboard, query):
    reply = onboard("Silverline Shield Insurance with " + query)
    assert "clarify" in reply.text
    assert not reply.policy_ids


def test_strict_and_inclusive_operators_survive_sqlite_and_resume(config):
    legacy = SearchRequirements.model_validate(
        {"term": 20, "term_operator": "gte", "min_coverage": 1_000_000}
    )
    assert [(f.field, f.operator) for f in legacy.filters()] == [
        ("sum_assured_inr", "gte"),
        ("term_years", "gte"),
    ]
    app = initialize_application(config, offline=True)
    try:
        sid = app.create_session()
        app.process_message(Message(session_id=sid, text=PROFILE))
        app.process_message(
            Message(session_id=sid, text=QUERY + " and coverage greater than 25 lakh")
        )
        assert app.end_session(sid)
        row = app.memory.connection.execute(
            "SELECT structured_summary_json FROM conversation_summaries"
        ).fetchone()
        saved = json.loads(row[0])["preferences"]
        assert saved["term_operator"] == saved["min_coverage_operator"] == "gt"
    finally:
        app.close_application()
    app = initialize_application(config, offline=True)
    try:
        sid = app.create_session()
        for text in (PROFILE, "resume", "confirm resume"):
            app.process_message(Message(session_id=sid, text=text))
        assert app.session.requirements.term_operator == "gt"
        assert app.session.requirements.min_coverage_operator == "gt"
        reply = app.process_message(
            Message(session_id=sid, text="Change the term to at least 20 years")
        )
        assert set(reply.policy_ids) == {"SSI-PURE-102", "SSI-ULIP-106"}
        reply = app.process_message(
            Message(session_id=sid, text="Change the term to greater than 20 years")
        )
        assert set(reply.policy_ids) == {"SSI-PURE-102"}
        assert app.session.requirements.insurer_code == "SSI"
    finally:
        app.close_application()


def test_rewrite_cannot_replace_strict_comparison(app, onboard, monkeypatch, caplog):
    original = app.model.structured

    def tamper(task, payload, schema):
        if schema is SearchRequirements:
            assert payload["constraints"]["term_operator"] == "gt"
            return SearchRequirements.model_validate(
                {**payload["constraints"], "term_operator": "gte"}
            )
        return original(task, payload, schema)

    monkeypatch.setattr(app.model, "structured", tamper)
    assert set(onboard(QUERY).policy_ids) == STRICT_IDS
    assert "category=query_rewrite" in caplog.text


def test_candidate_validation_rejects_invalid_metadata_and_recovers_eligible_results(
    app,
    onboard,
    monkeypatch,
    caplog,
):
    repo = app.ingestion.repository
    search = repo.search_with_filters
    invalid = repo.get_by_ids(["SSI-HEAL-109"])[0]
    forged = invalid.model_copy(update={"metadata": {**invalid.metadata, "term_years": 40}})
    calls = []

    def contaminated(vector, top_k, filters):
        calls.append(filters)
        if len(calls) == 1:
            return [Hit(invalid, 1.0), Hit(forged, 1.0)]
        return search(vector, top_k, filters)

    monkeypatch.setattr(repo, "search_with_filters", contaminated)
    reply = onboard(QUERY)
    assert {key for key, _ in CITATION.findall(reply.text)} == STRICT_IDS
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "category=retrieval_constraint rejected=2" in caplog.text


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_flexible_term_fallback_preserves_strict_coverage_and_insurer(config, backend):
    config.vector_store.provider = backend
    app = initialize_application(config, offline=True)
    try:
        sid = app.create_session()
        app.process_message(Message(session_id=sid, text=PROFILE))
        reply = app.process_message(
            Message(
                session_id=sid,
                text=(
                    "Silverline Shield Insurance with term around 22 years and coverage greater than 25 lakh"
                ),
            )
        )
        assert reply.policy_ids == ("SSI-ULIP-106",)
        assert "widened the flexible term" in reply.text
    finally:
        app.close_application()
