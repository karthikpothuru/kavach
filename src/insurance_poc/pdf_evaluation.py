"""Measure policy ranking and label-backed PDF evidence retrieval."""

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter

from insurance_poc.config import Embedding, Settings
from insurance_poc.providers.embeddings import HuggingFace, OfflineEmbedding, close_embedding
from insurance_poc.rag.grounding import build_context
from insurance_poc.rag.ingestion import Ingestion
from insurance_poc.rag.retrieval import Retriever


def _average(samples):
    return {name: round(mean(values), 6) for name, values in samples.items() if values}


def _matches(doc, item):
    meta = doc.metadata
    return (
        meta.get("source_file") == item["source_file"]
        and meta["page_start"] <= item["page"] <= meta["page_end"]
        and meta["section_name"] in ("", item["primary_section"])
    )


def _measure(config, ingestion, embedding, items, split):
    repository = ingestion.run()
    retriever = Retriever(
        repository,
        embedding,
        {doc.id: doc for doc in ingestion.documents},
        config.retrieval,
        ingestion.report,
    )
    policies = {doc.id: doc for doc in ingestion.policies}
    results = defaultdict(lambda: defaultdict(list))
    times = defaultdict(list)
    budget = config.context.max_context_tokens - config.llm.max_output_tokens - 400
    for item in items:
        partition = item["split"]
        if split != "all" and partition != split:
            continue
        expected = item["doc_id"]
        question = item["question"]
        stats = results[partition]
        start = perf_counter()
        ranked = retriever.ranked_evidence(question, limit=repository.count())
        ids = list(dict.fromkeys(hit.document.metadata["doc_id"] for hit in ranked))[:5]
        evidence = retriever.policy_evidence(question, (expected,))
        times[partition].append((perf_counter() - start) * 1000)
        found = expected in ids
        stats["policy_recall_at_5"].append(found)
        stats["normalized_recall_at_5"].append(found)
        stats["policy_precision_at_5"].append(int(found) / max(len(ids), 1))
        stats["unique_policy_results"].append(len(ids) == len(set(ids)))
        stats["scoped_hard_constraint_correctness"].append(
            bool(evidence) and all(doc.metadata["doc_id"] == expected for doc in evidence)
        )
        chunks = tuple(evidence) if config.ingestion.source == "pdf" else ()
        context = build_context(
            config, "Evaluate evidence", [policies[expected]], None, [], None, chunks, question
        )
        stats["context_utilization"].append(context.estimated_tokens / budget)
        stats["context_units"].append(len(context.chunks))
        answer = " ".join(item["expected_answer"].casefold().split())
        stats["expected_text_in_context"].append(
            answer in " ".join(json.dumps(context.payload["evidence"]).casefold().split())
            if not chunks
            else any(answer in unit["text"].casefold() for unit in context.chunks.values())
        )
        if config.ingestion.source == "pdf":
            primary = [doc for doc in evidence if _matches(doc, item)]
            primary_rank = next(
                (i for i, doc in enumerate(evidence, 1) if _matches(doc, item)), None
            )
            stats["primary_page_section_hit_at_6"].append(bool(primary))
            stats["primary_evidence_mrr"].append(1 / primary_rank if primary_rank else 0)
            stats["primary_evidence_in_context"].append(
                any(doc.id in context.chunks for doc in primary)
            )
            stats["primary_answer_text_in_context"].append(
                any(
                    doc.id in context.chunks and answer in context.chunks[doc.id]["text"].casefold()
                    for doc in primary
                )
            )
            if config.ingestion.chunking.strategy == "section":
                stats["primary_section_hit_at_6"].append(
                    any(doc.metadata["section_name"] == item["primary_section"] for doc in evidence)
                )
    details = {
        name: {
            "cases": len(times[name]),
            **_average(samples),
            "retrieval_median_ms": round(median(times[name]), 3),
            "retrieval_p95_ms": round(quantiles(times[name], n=100)[94], 3),
        }
        for name, samples in results.items()
    }
    return {"ingestion": asdict(ingestion.report), "splits": details}


def evaluate_pdf(settings: Settings, *, split: str, local: bool) -> int:
    items = json.loads(settings.evaluation.pdf_dataset_path.read_text(encoding="utf-8"))
    if (
        len({item["id"] for item in items}) != len(items)
        or {
            partition: sum(item["split"] == partition for item in items)
            for partition in ("development", "held_out")
        }
        != {"development": 192, "held_out": 48}
        or len(items) != 240
    ):
        raise ValueError("Expected 192 development and 48 held-out PDF fixtures.")
    started = perf_counter()
    embedding = HuggingFace(Embedding()) if local else OfflineEmbedding()
    model_seconds = perf_counter() - started
    runs = {}
    try:
        for index, (mode, strategy) in enumerate(
            (("csv", "section"), ("pdf", "section"), ("pdf", "recursive"))
        ):
            for offset, backend in enumerate(("chroma", "faiss"), 1):
                config = settings.model_copy(deep=True)
                config.ingestion.source = mode
                config.ingestion.chunking.strategy = strategy
                config.vector_store.provider = backend
                config.embedding.dimensions = "auto"
                ingestion = Ingestion(config, embedding)
                run_id = f"E{index * 2 + offset:02}"
                try:
                    runs[run_id] = _measure(config, ingestion, embedding, items, split)
                    print(
                        f"{run_id} {mode}/{strategy}/{backend} "
                        f"indexed={ingestion.report.indexed_count}",
                        flush=True,
                    )
                finally:
                    ingestion.close()
    finally:
        close_embedding(embedding)
    out = Path("evals/reports") / f"pdf-comparison-{embedding.provider}-{split}.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(
            {
                "model_initialization_seconds": model_seconds,
                "runs": runs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(out)
    return 0
