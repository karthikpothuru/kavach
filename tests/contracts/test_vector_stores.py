from pathlib import Path

import pytest
from langchain_core.documents import Document

from insurance_poc.config import VectorStore
from insurance_poc.exceptions import IngestionError, ProviderError
from insurance_poc.providers.vector_store import Filter, create_repository


@pytest.fixture(params=["chroma", "faiss"])
def store(request, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    repository = create_repository(VectorStore(provider=request.param), 2)
    repository.initialize()
    yield repository
    repository.close()
    assert not list(Path(".").rglob("*"))


def doc(key, term, code="IHC"):
    return Document(
        id=key,
        page_content="synthetic wording",
        metadata={
            "term_years": term,
            "insurer_code": code,
            "policy_type": "pure_term",
            "sum_assured_inr": 10_000_000,
            "is_synthetic": True,
        },
    )


def test_empty_filter_score_and_contract(store):
    assert store.count() == 0
    assert store.search([1, 0], 5) == []
    assert store.get_by_ids([]) == []
    assert store.capabilities() == {"ephemeral", "cosine", "eq", "range", "compound"}
    docs = [doc(str(i), 10) for i in range(6)] + [doc("A", 40), doc("B", 30, "VCA")]
    store.add_documents(docs, [[1, 0]] * 6 + [[1, 1], [-1, 0]])
    assert store.count() == 8
    assert [hit.document.id for hit in store.search([2, 0], 5)] == list("01234")
    filters = (
        Filter(field="term_years", operator="gte", value=20),
        Filter(field="term_years", operator="lte", value=40),
        Filter(field="policy_type", value="pure_term"),
    )
    hits = store.search_with_filters([2, 0], 2, filters)
    assert [hit.document.id for hit in hits] == ["A", "B"]
    assert [hit.score for hit in hits] == pytest.approx([2**-0.5, -1], abs=1e-6)
    assert store.get_by_ids(["B", "missing", "A"]) == [docs[-1], docs[-2]]
    assert store.search_with_filters([1, 0], 1, (Filter(field="term_years", value=1),)) == []
    assert store.search_with_filters([1, 0], 0, filters) == []
    store.clear()
    assert store.count() == 0


def test_vector_write_rejects_duplicates_and_wrong_dimension(store):
    item = doc("A", 20)
    with pytest.raises(IngestionError):
        store.add_documents([item, item], [[1, 0], [1, 0]])
    with pytest.raises(ProviderError):
        store.add_documents([item], [[1, 0, 1]])
    store.add_documents([item], [[1, 0]])
    with pytest.raises(IngestionError):
        store.add_documents([item], [[1, 0]])
    assert store.count() == 1
