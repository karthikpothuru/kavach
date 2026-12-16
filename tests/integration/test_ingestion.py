import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from insurance_poc.__main__ import main
from insurance_poc.exceptions import DatasetError, IngestionError, ProviderError
from insurance_poc.providers.embeddings import OfflineEmbedding
from insurance_poc.providers.vector_store import FaissRepository
from insurance_poc.rag.dataset import COLUMNS, PHASE_TYPES, read_source, transform
from insurance_poc.rag.ingestion import Ingestion

FINGERPRINT = "b03122ef0b8c8ee753e1496c933d3715c1e8268077223f72261243025308e9fe"


@pytest.mark.parametrize("backend", ["chroma", "faiss"])
def test_60_verified_once_exact_metadata_and_only_summary_embedded(config, backend):
    with config.dataset.path.open(newline="", encoding="utf-8-sig") as stream:
        csv_records = list(csv.DictReader(stream))
    assert len(csv_records) == 60
    assert Counter(row["policy_type"] for row in csv_records) == dict.fromkeys(PHASE_TYPES, 10)
    calls = []

    class Recording(OfflineEmbedding):
        def embed_documents(self, texts):
            calls.extend(texts)
            return super().embed_documents(texts)

    config.vector_store.provider = backend
    config.embedding.batch_size = 7
    service = Ingestion(config, Recording())
    index = service.run()
    try:
        assert service.run() is index
        assert index.count() == 60
        assert calls == [row["policy_wording_summary"] for row in csv_records]
        assert service.report.ready and service.report.fingerprint == FINGERPRINT
        assert service.report.embedded_count == 60
        assert service.report.dimensions == 256
        items = index.get_by_ids([row["doc_id"] for row in csv_records])
        for item, record in zip(items, csv_records, strict=True):
            assert set(item.metadata) == set(COLUMNS) - {"policy_wording_summary"}
            assert item.metadata["uin"] == record["uin"]
            assert item.metadata["policy_type_display"] == record["policy_type_display"]
            assert item.metadata["insurer_code"] == record["insurer_code"]
            assert item.metadata["is_synthetic"] is True
            assert item.metadata["sum_assured_inr"] == int(record["sum_assured_inr"])
        report_path = Path(config.dataset.path.parent.parent) / "data"
        assert sorted(p.name for p in report_path.glob("*.csv")) == [config.dataset.path.name]
    finally:
        service.close()


@pytest.mark.parametrize(
    "mutation",
    [
        {"doc_id": "BAD"},
        {"uin": "BAD"},
        {"policy_type": "unsupported"},
        {"term_years": "0"},
        {"sum_assured_inr": "2 crore"},
        {"grace_days": "-1"},
        {"freelook_days": "1.5"},
        {"waiting_period_days": "y"},
        {"is_synthetic": "false"},
        {"insurer_name": ""},
        {"sample_exclusion": "  "},
        {"policy_wording_summary": "Missing synthetic label".replace("synthetic", "fictional")},
        {"insurer_code": "!"},
        {"policy_type_display": "4"},
        {"category_group": "General / Health Insurance"},
        {"policy_wording_summary": "Synthetic wording with private contact at mira@example.test."},
    ],
)
def test_rejects_invalid_field(config, mutation):
    source = read_source(config.dataset.path)
    source.records[0].update(mutation)
    with pytest.raises(DatasetError):
        transform(source)


@pytest.mark.parametrize("field", ["doc_id", "uin"])
def test_uniqueness(config, field):
    source = read_source(config.dataset.path)
    same_insurer = next(
        row
        for row in source.records[1:]
        if row["insurer_code"] == source.records[0]["insurer_code"]
    )
    same_insurer[field] = source.records[0][field]
    with pytest.raises(DatasetError, match="duplicate"):
        transform(source)


def test_bad_header_encoding_and_partial_csv(config, tmp_path):
    path = tmp_path / "bad.csv"
    for content in [b"doc_id,uin\nA,B", b"\xff\xff", b""]:
        path.write_bytes(content)
        with pytest.raises(DatasetError):
            read_source(path)
    path.write_bytes(config.dataset.path.read_bytes().rsplit(b"\n", 2)[0])
    source = read_source(path)
    with pytest.raises(DatasetError):
        transform(source)


def test_invalid_dimension_and_partial_embedding_batch(config):
    config.embedding.dimensions = 4
    wrong = Ingestion(config, OfflineEmbedding())
    with pytest.raises(ProviderError, match="dimension"):
        wrong.run()
    assert wrong.repository is None and not wrong.report.ready

    class Partial(OfflineEmbedding):
        def embed_documents(self, texts):
            return super().embed_documents(texts[:-1])

    config.embedding.dimensions = "auto"
    incomplete = Ingestion(config, Partial())
    with pytest.raises(IngestionError, match="partial"):
        incomplete.run()
    assert incomplete.repository is None
    assert incomplete.report.indexed_count == 0
    assert incomplete.report.failed_records == 60


def test_partial_index_is_closed_and_unpublished(config):
    class PartialFaiss(FaissRepository):
        def add_documents(self, docs, vectors):
            super().add_documents(docs[:-1], vectors[:-1])

    repository = PartialFaiss(256)
    ingestion = Ingestion(config, OfflineEmbedding(), factory=lambda *_: repository)
    with pytest.raises(IngestionError, match="Index count"):
        ingestion.run()
    assert repository.count() == 0
    assert ingestion.repository is None and not ingestion.report.ready


def test_independent_command_reports(config, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DATASET__PATH", str(config.dataset.path))
    destination = tmp_path / "report.json"
    assert main(["ingest", "--offline", "--vector", "faiss", "--report", str(destination)]) == 0
    expected = json.loads(destination.read_text())
    assert expected == json.loads(capsys.readouterr().out)
    assert expected["ephemeral"] is True and expected["indexed_count"] == 60
    assert expected["fingerprint"] == FINGERPRINT
