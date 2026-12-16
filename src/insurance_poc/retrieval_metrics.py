"""Ranked retrieval metrics for the Phase 1A acceptance fixture."""

from math import log2
from statistics import mean

KS = (1, 3, 5)


def _dcg(gains):
    return sum((2**gain - 1) / log2(index + 2) for index, gain in enumerate(gains))


def rank_metrics(actual, relevant, partial=()):
    relevant = set(relevant)
    partial = set(partial) - relevant
    count = len(relevant)
    result = {"relevant_count": count}
    for k in KS:
        returned = actual[:k]
        hits = len(set(returned) & relevant)
        ceiling_count = min(k, count)
        result.update(
            {
                f"returned_at_{k}": len(returned),
                f"hits_at_{k}": hits,
                f"precision_at_{k}": hits / len(returned) if returned else 0.0,
                f"recall_at_{k}": hits / count if count else None,
                f"ceiling_at_{k}": ceiling_count / count if count else None,
                f"ceiling_normalized_recall_at_{k}": hits / ceiling_count if count else None,
                f"bounded_recall_at_{k}": hits / count if 0 < count <= k else None,
            }
        )
    if not count:
        return result
    seen = set()
    gains = []
    for key in actual[:5]:
        gains.append((2 if key in relevant else int(key in partial)) if key not in seen else 0)
        seen.add(key)
    ideal = ([2] * min(5, count) + [1] * min(5, len(partial)))[:5]
    result.update(
        mrr=next((1 / i for i, key in enumerate(actual, 1) if key in relevant), 0.0),
        hit_rate_at_5=float(bool(set(actual[:5]) & relevant)),
        ndcg_at_5=_dcg(gains) / _dcg(ideal),
    )
    return result


def aggregate_rankings(rows):
    positive = [row for row in rows if row["relevant_count"]]
    counts = {
        "positive_queries": len(positive),
        "zero_relevant_queries": len(rows) - len(positive),
    }
    metrics = {}
    for k in KS:
        bounded = [row for row in positive if row["relevant_count"] <= k]
        counts[f"bounded_relevance_at_{k}"] = len(bounded)
        counts[f"above_relevance_cap_at_{k}"] = len(positive) - len(bounded)
        for key in (
            f"precision_at_{k}",
            f"recall_at_{k}",
            f"ceiling_at_{k}",
            f"ceiling_normalized_recall_at_{k}",
            f"bounded_recall_at_{k}",
        ):
            scores = [row[key] for row in positive if row[key] is not None]
            metrics[key] = mean(scores) if scores else None
        hits = sum(row[f"hits_at_{k}"] for row in positive)
        total = sum(row["relevant_count"] for row in positive)
        ceiling = sum(min(k, row["relevant_count"]) for row in positive)
        returned = sum(row[f"returned_at_{k}"] for row in positive)
        metrics.update(
            {
                f"micro_recall_at_{k}": hits / total if total else None,
                f"micro_ceiling_at_{k}": ceiling / total if total else None,
                f"micro_ceiling_normalized_recall_at_{k}": hits / ceiling if ceiling else None,
                f"micro_precision_at_{k}": hits / returned
                if returned
                else 0.0
                if positive
                else None,
            }
        )
    for key in ("mrr", "hit_rate_at_5", "ndcg_at_5"):
        metrics[key] = mean(row[key] for row in positive) if positive else None
    return metrics, counts


def retrieval_gates(metrics, counts):
    return {
        "positive_queries_present": counts["positive_queries"] > 0,
        "no_match_queries_present": counts.get("no_match_queries", 0) > 0,
        "ceiling_normalized_recall_at_5": (metrics["ceiling_normalized_recall_at_5"] or 0) >= 0.90,
        "bounded_recall_at_5": counts["bounded_relevance_at_5"] > 0
        and (metrics["bounded_recall_at_5"] or 0) >= 0.90,
        **{
            key: metrics.get(key) == 1
            for key in (
                "filter_correct",
                "hard_constraints",
                "no_match_correct",
                "decision_correct",
            )
        },
    }
