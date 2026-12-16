import json
import re
from pathlib import Path

import pytest

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.evaluation import PROFILE, PRIVATE
from insurance_poc.exceptions import DatasetError, IngestionError
from insurance_poc.providers.embeddings import OfflineEmbedding
from insurance_poc.providers.llm import OfflineLLM
from insurance_poc.rag.grounding import PDFResult, build_context, validate_pdf_quotes
from insurance_poc.rag.ingestion import Ingestion
from insurance_poc.rag.policy_pdf import load_policy_pdfs
from insurance_poc.rag.requirements import SearchRequirements, extract_requirements
from insurance_poc.ui.cli import chat

DOC = "SSI-PURE-102"


class QuoteModel(OfflineLLM):
    """Select a supplied fixture quote while testing production validation."""

    def structured(self, task, payload, schema):
        if schema is not PDFResult:
            return super().structured(task, payload, schema)
        if "dental" in payload["question"]:
            return PDFResult(quotes=[])
        quotes = []
        patterns = {
            "acknowledged": [
                r"original sample exclusion[^.!?]+\.",
                r"the fictional acknowledgement target[^.!?]+\.",
            ],
        }.get(
            "acknowledged" if "acknowledged" in payload["question"] else "",
            [r"[^.!?]*submit the claim through [^.!?]+\."],
        )
        for policy in payload["evidence"]:
            for pattern in patterns:
                for unit in payload["pdf_evidence"]:
                    match = re.search(pattern, unit["text"], re.I)
                    if match and unit["doc_id"] == policy["facts"]["doc_id"]:
                        quotes.append(
                            {
                                **{key: value for key, value in unit.items() if key != "text"},
                                "quote": match.group().strip(),
                            }
                        )
                        break
        return PDFResult.model_validate({"quotes": quotes})


@pytest.fixture
def section_app(config):
    config.ingestion.source = "pdf"
    config.vector_store.provider = "faiss"
    instance = initialize_application(config, model=QuoteModel(), offline=True)
    yield instance
    instance.close_application()


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
@pytest.mark.parametrize("strategy", ["section", "recursive"])
def test_pdf_indexes_all_chunks_and_returns_unique_eligible_policies(config, backend, strategy):
    config.ingestion.source = "pdf"
    config.ingestion.chunking.strategy = strategy
    config.vector_store.provider = backend
    app = initialize_application(config, offline=True)
    try:
        ing = app.ingestion
        assert ing.report.ready
        assert ing.report.source_count == 60
        assert ing.report.source_pdf_count == 60
        assert ing.report.extracted_page_count == 360
        assert ing.report.logical_section_count == 720
        assert ing.report.indexed_count == ing.report.generated_chunk_count == len(ing.documents)
        assert ing.report.indexed_count > 60
        assert len({doc.id for doc in ing.documents}) == ing.report.indexed_count
        assert ing.run() is ing.repository
        req = SearchRequirements(policy_type="pure_term", category_group="Life Insurance")
        ranked = app.orchestrator.retriever.search(req)
        ids = [hit.document.metadata["doc_id"] for hit in ranked.hits]
        assert len(set(ids)) == len(ids) == 5
        assert all(hit.document.metadata["policy_type"] == "pure_term" for hit in ranked.hits)
        narrow = extract_requirements(
            "pure term policies with term exactly 40 years and coverage at least 2 crore",
            None,
            app.orchestrator.documents,
        )
        assert app.orchestrator.retriever.search(narrow).hits
        assert all(
            hit.document.metadata["term_years"] == 40
            and hit.document.metadata["sum_assured_inr"] >= 20_000_000
            for hit in app.orchestrator.retriever.search(narrow).hits
        )
    finally:
        app.close_application()


def test_invalid_pdf_does_not_publish_ready_index(config, tmp_path):
    config.ingestion.source = "pdf"
    config.ingestion.pdf_root = tmp_path
    ingestion = Ingestion(config, OfflineEmbedding())
    with pytest.raises(DatasetError):
        ingestion.run()
    assert not ingestion.report.ready
    assert ingestion.repository is None
    assert not ingestion.documents
    assert ingestion.report.indexed_count == 0


def test_all_fixture_answers_verified_from_primary_source(section_app):
    config = section_app.settings
    policies = list(section_app.ingestion.policies)
    pdfs = {doc.source_file: doc for doc in load_policy_pdfs(config.ingestion.pdf_root, policies)}
    fixtures = json.loads(config.evaluation.pdf_dataset_path.read_text(encoding="utf-8"))
    assert len(fixtures) == 240
    for case in fixtures:
        pdf = pdfs[case["source_file"]]
        assert case["expected_answer"].casefold() in " ".join(
            pdf.pages[case["page"] - 1].casefold().split()
        )
        assert any(section.title == case["primary_section"] for section in pdf.sections)


def test_pdf_turns_keep_policy_ids_for_search_followup_and_comparison(section_app):
    session_id = section_app.create_session()

    def ask(text):
        return section_app.process_message(Message(session_id=session_id, text=text))

    assert "Profile ready" in ask(PROFILE).text
    matches = ask("Find pure term policies with term greater than 20 years")
    assert len(set(matches.policy_ids)) == 4
    comparison = ask("Compare the first two policies")
    assert comparison.policy_ids == matches.policy_ids[:2]
    quote = ask("Where do I submit a claim for the second policy?")
    assert quote.policy_ids == (matches.policy_ids[1],)
    assert "Page: 5 | Section: Claim Settlement Process" in quote.text
    assert "submit the claim through" in quote.text
    direct = ask(f"Where do I lodge a claim for {DOC}?")
    assert direct.policy_ids == (DOC,)
    assert "designated servicing branch" in direct.text
    missing = ask("What is dental coverage for SSI-PURE-102?")
    assert "cannot answer" in missing.text
    unknown = ask("How do I file a claim for SSI-PURE-999?")
    assert "unavailable" in unknown.text
    assert not ask("Find pure term policies with term exactly 20 years").policy_ids


@pytest.mark.parametrize("strategy", ["section", "recursive"])
def test_multi_section_and_cross_policy_quotes(config, strategy):
    config.ingestion.source = "pdf"
    config.ingestion.chunking.strategy = strategy
    app = initialize_application(config, model=QuoteModel(), offline=True)
    try:
        sid = app.create_session()
        app.process_message(Message(session_id=sid, text=PROFILE))
        compound = app.process_message(
            Message(
                session_id=sid,
                text=f"For {DOC}, what exclusion applies and how soon is a claim acknowledged?",
            )
        )
        assert "pre-existing conditions" in compound.text
        assert "2 business days" in compound.text
        assert "Page: 4" in compound.text and "Page: 5" in compound.text
        compare = app.process_message(
            Message(
                session_id=sid,
                text=f"Compare where claims are submitted for {DOC} and HML-PURE-103",
            )
        )
        assert compare.policy_ids == (DOC, "HML-PURE-103")
        assert "designated servicing branch" in compare.text
        assert "registered claims mailbox" in compare.text
    finally:
        app.close_application()


def test_pdf_cli_and_streamlit_render_same_verified_citations(section_app, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from insurance_poc import bootstrap

    query = f"How do I submit a claim for {DOC}?"
    inputs = iter((PROFILE, query, "exit"))
    output = []
    chat(section_app, lambda _: next(inputs), output.append)
    assert "Page: 5 | Section: Claim Settlement Process" in output[2]
    st.cache_resource.clear()
    monkeypatch.setattr(bootstrap, "initialize_application", lambda: section_app)
    script = Path(__file__).resolve().parents[2] / "src/insurance_poc/ui/streamlit_app.py"
    browser = AppTest.from_file(str(script), default_timeout=15).run()
    browser.chat_input[0].set_value(PROFILE).run()
    browser.chat_input[0].set_value(query).run()
    assert not browser.exception
    assert browser.session_state["history"][-1][1] == output[2]
    assert not any(fragment in "\n".join(output).casefold() for fragment in PRIVATE)
    st.cache_resource.clear()


def test_pdf_partial_batch_does_not_publish(config):
    class PartialEmbedding(OfflineEmbedding):
        def embed_documents(self, texts):
            return super().embed_documents(texts)[:-1]

    config.ingestion.source = "pdf"
    ingestion = Ingestion(config, PartialEmbedding())
    with pytest.raises(IngestionError, match="partial batch"):
        ingestion.run()
    assert ingestion.report.generated_chunk_count > 60
    assert ingestion.report.failed_chunk_count == ingestion.report.generated_chunk_count
    assert not ingestion.report.ready
    assert ingestion.repository is None


def test_pdf_quotes_must_match_current_context(section_app):
    orch = section_app.orchestrator
    docs = [orch.documents[DOC]]
    chunks = orch.retriever.policy_evidence("claims submission branch " + DOC, (DOC,))
    context = build_context(section_app.settings, "answer", docs, None, [], None, tuple(chunks))
    unit = next(iter(context.chunks.values()))
    quote = {key: value for key, value in unit.items() if key != "text"}
    quote["quote"] = unit["text"][:70]
    assert validate_pdf_quotes(PDFResult(quotes=[quote]), context)
    for changes in (
        {"page_start": 90},
        {"section": "Invented"},
        {"uin": "INCORRECT"},
        {"doc_id": "OTHER-PURE-000"},
        {"chunk_id": "wrong"},
        {"quote": "A fictional benefit not present in the provided context."},
    ):
        assert not validate_pdf_quotes(PDFResult(quotes=[{**quote, **changes}]), context)
    assert not validate_pdf_quotes(PDFResult(quotes=[quote, quote]), context)
    assert context.estimated_tokens <= (
        section_app.settings.context.max_context_tokens
        - section_app.settings.llm.max_output_tokens
        - 400
    )


def test_pdf_checkpoint_recovers_policy_identity(config):
    config.ingestion.source = "pdf"
    app = initialize_application(config, offline=True)
    try:
        sid = app.create_session()
        app.process_message(Message(session_id=sid, text=PROFILE))
        first = app.process_message(Message(session_id=sid, text=f"Show {DOC}"))
        assert first.policy_ids == (DOC,)
        app.process_message(Message(session_id=sid, text="exit"))
    finally:
        app.close_application()
    config.ingestion.chunking.strategy = "recursive"
    app = initialize_application(config, offline=True)
    try:
        sid = app.create_session()
        app.process_message(Message(session_id=sid, text=PROFILE))
        app.process_message(Message(session_id=sid, text="/resume"))
        resumed = app.process_message(Message(session_id=sid, text="confirm resume"))
        assert DOC in resumed.text
    finally:
        app.close_application()
