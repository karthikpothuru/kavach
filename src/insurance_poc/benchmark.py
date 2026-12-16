"""Measure each engineering target with isolated memory and offline providers."""

import json
import platform
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.config import Settings
from insurance_poc.evaluation import PROFILE
from insurance_poc.memory import Checkpoint, Summary
from insurance_poc.providers.embeddings import OfflineEmbedding
from insurance_poc.rag.ingestion import Ingestion
from insurance_poc.rag.requirements import SearchRequirements

ITERATIONS = 15


def _measure(samples, name, operation):
    start = perf_counter()
    result = operation()
    samples[name].append((perf_counter() - start) * 1000)
    return result


def benchmark(settings: Settings) -> int:
    results = {}
    targets = settings.performance
    limits = {
        "ingestion": targets.ingestion_target_seconds * 1000,
        "retrieval": targets.retrieval_target_ms,
        "response": targets.response_target_seconds * 1000,
        "sqlite_read": targets.memory_read_target_ms,
        "sqlite_write": targets.memory_write_target_ms,
    }
    for backend in ("chroma", "faiss"):
        config = settings.model_copy(deep=True)
        config.vector_store.provider = backend
        config.embedding.dimensions = "auto"
        config.memory.long_term.enabled = True
        config.memory.long_term.provider = "sqlite"
        config.memory.summarization.trigger_turn_count = 5
        config.observability.log_level = "WARNING"
        samples = {key: [] for key in (*limits, "response_with_summary")}
        with TemporaryDirectory(prefix="insurance-benchmark-") as temporary:
            config.memory.long_term.database_path = Path(temporary) / "benchmark.db"
            embedding = OfflineEmbedding()
            for _ in range(ITERATIONS):
                ingestion = Ingestion(config, embedding)
                _measure(samples, "ingestion", ingestion.run)
                ingestion.close()
            app = initialize_application(config, offline=True)
            try:
                sid = app.create_session()
                app.process_message(Message(session_id=sid, text=PROFILE))
                query = Message(
                    session_id=sid,
                    text="Find a 40-year pure term policy with minimum 1 crore coverage",
                )
                constraint = SearchRequirements(
                    policy_type="pure_term",
                    category_group="Life Insurance",
                    term=40,
                    min_coverage=10_000_000,
                )
                fingerprint = app.ingestion.report.fingerprint
                for i in range(ITERATIONS):
                    _measure(
                        samples, "retrieval", lambda: app.orchestrator.retriever.search(constraint)
                    )
                    for tick in range(5):
                        _measure(
                            samples,
                            "response_with_summary" if tick == 4 else "response",
                            lambda: app.process_message(query),
                        )
                    _measure(samples, "sqlite_read", lambda: app.memory.latest(""))
                app.end_session(sid)
                ticket = app.memory.start()
                for i in range(ITERATIONS):
                    checkpoint = Checkpoint(
                        Summary(preferences=constraint), i + 1, i + 1, fingerprint
                    )
                    _measure(samples, "sqlite_write", lambda: app.memory.save(ticket, checkpoint))
                app.memory.end(ticket)
            finally:
                app.close_application()
        stats = {}
        for name, values in samples.items():
            median = statistics.median(values)
            p95 = statistics.quantiles(values, n=20, method="inclusive")[18]
            stats[name] = {
                "samples": len(values),
                "median_ms": round(median, 3),
                "p95_ms": round(p95, 3),
                "max_ms": round(max(values), 3),
                "target_ms": limits.get(name),
                "p95_meets_target": p95 <= limits[name] if name in limits else None,
            }
        results[backend] = stats
    data = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "language_model": "deterministic-fixture-v1",
        "embedding": OfflineEmbedding.model,
        "dataset_size": 60,
        "iterations_per_provider": ITERATIONS,
        "cold_model_initialization_or_download": "not exercised",
        "live_provider_measurement": "not exercised",
        "results": results,
    }
    output = Path("evals/reports/benchmark.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Benchmark written to {output}")
    return 0
