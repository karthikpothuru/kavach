import pytest

from insurance_poc.retrieval_metrics import aggregate_rankings, rank_metrics, retrieval_gates


@pytest.mark.parametrize(
    ("count", "actual", "standard", "ceiling", "normalized", "bounded", "precision"),
    [
        (10, [0, 1, 2, 3, 4], 0.5, 0.5, 1, None, 1),
        (5, [0, 1, 2, 3, 4], 1, 1, 1, 1, 1),
        (3, [0, 1, 2], 1, 1, 1, 1, 1),
        (3, [0, 1], 2 / 3, 1, 2 / 3, 2 / 3, 1),
        (10, [0, 1, 2], 0.3, 0.5, 0.6, None, 1),
        (0, [], None, None, None, None, 0),
        (0, [1], None, None, None, None, 0),
        (3, [0, 0, 0, 1, 1, 2], 2 / 3, 1, 2 / 3, 2 / 3, 0.4),
        (3, [], 0, 1, 0, 0, 0),
    ],
)
def test_rank_metrics(count, actual, standard, ceiling, normalized, bounded, precision):
    row = rank_metrics(actual, range(count))
    for k, value in {
        "recall_at_5": standard,
        "ceiling_at_5": ceiling,
        "ceiling_normalized_recall_at_5": normalized,
        "bounded_recall_at_5": bounded,
        "precision_at_5": precision,
    }.items():
        assert row[k] == value
    if count == 0:
        assert "mrr" not in row


def test_macro_and_micro_with_mixed_relevance_set_sizes():
    metrics, counts = aggregate_rankings(
        [
            rank_metrics([1, 2, 3, 4, 5], range(1, 11)),
            rank_metrics([1, 99], range(1, 3)),
            rank_metrics([1], []),
        ]
    )
    assert counts["positive_queries"] == 2
    assert counts["zero_relevant_queries"] == 1
    assert counts["above_relevance_cap_at_5"] == counts["bounded_relevance_at_5"] == 1
    assert metrics["recall_at_5"] == 0.5
    assert metrics["ceiling_at_5"] == 0.75
    assert metrics["ceiling_normalized_recall_at_5"] == 0.75
    assert metrics["bounded_recall_at_5"] == 0.5
    assert metrics["micro_recall_at_5"] == 0.5
    assert metrics["micro_ceiling_at_5"] == 7 / 12
    assert metrics["micro_ceiling_normalized_recall_at_5"] == 6 / 7
    assert metrics["precision_at_5"] == 0.75
    assert metrics["micro_precision_at_5"] == 6 / 7


def test_empty_required_subsets_cannot_pass():
    for rows in ([], [rank_metrics([0, 1, 2, 3, 4], range(10))]):
        metrics, counts = aggregate_rankings(rows)
        gates = retrieval_gates(metrics, counts)
        assert not gates["bounded_recall_at_5"]
        assert not gates["no_match_queries_present"]
    assert metrics["bounded_recall_at_5"] is None
