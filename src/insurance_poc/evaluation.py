"""Independent offline evaluation of conversational outputs and durable state."""

import csv
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.config import Settings
from insurance_poc.rag.dataset import NUMBERS
from insurance_poc.retrieval_metrics import rank_metrics

PROFILE = (
    "first name: Mira, last name: Verma, date of birth: 1991-05-17, "
    "phone: +919876543210, email: mira@example.test, country: India"
)
PRIVATE = ("mira", "verma", "1991-05-17", "9876543210", "example.test")
CITATION = re.compile(r"\[([A-Z]{3}-[A-Z]{4}-\d{3}) \| UIN: ([A-Z0-9]+)\]")
RENDERED_FIELDS = {
    "Term": ("term_years", " years"),
    "Coverage": ("sum_assured_inr", ""),
    "Grace period": ("grace_days", " days"),
    "Free-look period": ("freelook_days", " days"),
    "Initial waiting period": ("waiting_period_days", " days"),
    "Sample exclusion": ("sample_exclusion", ""),
}
RANKED = {
    "recall_at_5",
    "precision_at_5",
    "recall_ceiling",
    "ceiling_normalized_recall_at_5",
    "bounded_recall_at_5",
}
THRESHOLDS = {
    "ceiling_normalized_recall_at_5": 0.90,
    "bounded_recall_at_5": 0.90,
    "metadata_filter_correctness": 1.0,
    "hard_constraints": 1.0,
    "citation_validity": 1.0,
    "numeric_accuracy": 1.0,
    "faithfulness": 0.95,
    "intent_accuracy": 0.95,
    "followup_accuracy": 0.95,
    "summary_consistency": 0.95,
    "historical_recall": 0.95,
    "current_precedence": 1.0,
    "cross_session_recovery": 1.0,
    "no_match": 1.0,
    "memory_deletion": 1.0,
    "zero_pii_leaks": 1.0,
    "zero_raw_transcripts": 1.0,
    "zero_unsupported_claims": 1.0,
    "zero_duplicate_summary_updates": 1.0,
}


class EvaluationLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def assess_claims(reply, manifest):
    citations = CITATION.findall(reply.text)
    citation_validity = [key for key, _ in citations] == list(reply.policy_ids) and all(
        key in manifest and uin == manifest[key]["uin"] for key, uin in citations
    )
    numeric, faithful = True, True
    chunks = CITATION.split(reply.text)
    for offset in range(1, len(chunks), 3):
        key, _, body = chunks[offset : offset + 3]
        if key not in manifest:
            numeric = faithful = False
            continue
        for label, value in re.findall(r"^- ([^:]+): (.+)$", body, re.M):
            if label not in RENDERED_FIELDS:
                faithful = False
                continue
            field, suffix = RENDERED_FIELDS[label]
            expected = manifest[key][field]
            if label == "Coverage":
                expected = f"INR {int(expected):,}"
            if value != expected + suffix:
                faithful = False
                numeric &= label == "Sample exclusion"
    return citation_validity, numeric, faithful


def evaluate(settings: Settings) -> int:
    if not settings.evaluation.enabled:
        print("Evaluation is disabled.")
        return 1
    cases = json.loads(settings.evaluation.dataset_path.read_text(encoding="utf-8"))
    if len(cases) < settings.evaluation.minimum_scenarios or len({c["id"] for c in cases}) != len(
        cases
    ):
        raise ValueError("Golden scenario count or uniqueness check failed.")
    with settings.dataset.path.open(encoding="utf-8-sig", newline="") as source:
        manifest = {row["doc_id"]: row for row in csv.DictReader(source)}
    measurements = defaultdict(list)
    results = []
    numerical_results = {}
    logger = logging.getLogger("insurance_poc")
    handler = EvaluationLog()
    logger.addHandler(handler)
    try:
        for vector in ("chroma", "faiss"):
            for case in cases:
                handler.messages.clear()
                start = perf_counter()
                with TemporaryDirectory(prefix="insurance-eval-") as temporary:
                    config = settings.model_copy(deep=True)
                    config.vector_store.provider = vector
                    config.ingestion.source = "csv"
                    config.embedding.dimensions = "auto"
                    config.memory.long_term.enabled = True
                    config.memory.long_term.provider = "sqlite"
                    config.memory.long_term.database_path = Path(temporary) / "eval.db"
                    numerical_ids = []
                    checks = _run_case(case, config, manifest, numerical_ids=numerical_ids)
                    if numerical_ids:
                        if vector == "chroma":
                            numerical_results[case["id"]] = numerical_ids
                        else:
                            checks["numerical_backend_parity"].extend(
                                left == right
                                for left, right in zip(
                                    numerical_results[case["id"]], numerical_ids, strict=True
                                )
                            )
                    log_text = "\n".join(handler.messages).casefold()
                    checks["zero_pii_leaks"].append(not any(token in log_text for token in PRIVATE))
                for metric, values in checks.items():
                    measurements[metric].extend(values)
                results.append(
                    {
                        "id": case["id"],
                        "category": case["category"],
                        "provider": vector,
                        "passed": all(
                            all(values) for key, values in checks.items() if key not in RANKED
                        ),
                        "failed_checks": [
                            metric for metric, values in checks.items() if not all(values)
                        ],
                        "retrieval": {
                            key: values for key, values in checks.items() if key in RANKED
                        },
                        **({"numerical_policy_ids": numerical_ids} if numerical_ids else {}),
                        "milliseconds": round((perf_counter() - start) * 1000, 2),
                    }
                )
    finally:
        logger.removeHandler(handler)
    metrics = {
        key: round(sum(values) / len(values), 6) for key, values in measurements.items() if values
    }
    passed = all(case["passed"] for case in results) and all(
        metrics.get(key, 0) >= target for key, target in THRESHOLDS.items()
    )
    detail = {
        "mode": "offline deterministic model and embeddings",
        "unique_scenarios": len(cases),
        "executions": len(results),
        "passed_executions": sum(case["passed"] for case in results),
        "acceptance_thresholds": THRESHOLDS,
        "metrics": metrics,
        "metric_observations": {key: len(values) for key, values in measurements.items()},
        "passed": passed,
        "results": results,
    }
    directory = Path("evals/reports")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "offline-evaluation.json").write_text(
        json.dumps(detail, indent=2) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Offline evaluation results",
        "",
        f"{detail['passed_executions']}/{len(results)} executions passed across both real vector stores.",
        f"Acceptance gate: {'passed' if passed else 'failed'}.",
        "Embeddings and language model were deterministic test fixtures.",
        "",
        "| Metric | Observed | Observations | Target |",
        "|---|---:|---:|---:|",
    ]
    lines.extend(
        f"| {key} | {value:.3f} | {len(measurements[key])} | {THRESHOLDS.get(key, 'measure')} |"
        for key, value in sorted(metrics.items())
    )
    failures = [result for result in results if result["failed_checks"]]
    limited = [
        item
        for item in results
        if any(value < 1 for value in item["retrieval"].get("recall_ceiling", []))
    ]
    if limited:
        lines.extend(["", "## Cases with more than five relevant policies", ""])
        for item in limited:
            observed = item["retrieval"]["recall_at_5"]
            ceiling = item["retrieval"]["recall_ceiling"]
            lines.append(
                f"- {item['provider']} {item['id']} observed recall "
                f"{', '.join(f'{value:.3f}' for value in observed)} with a ceiling of "
                f"{', '.join(f'{value:.3f}' for value in ceiling)}."
            )
    if failures:
        lines.extend(["", "## Failed checks", ""])
        lines.extend(
            f"- {item['provider']} {item['id']} {', '.join(item['failed_checks'])}"
            for item in failures
        )
    Path("docs/AI_EVALUATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{detail['passed_executions']}/{len(results)} case executions passed. Gate: {passed}.")
    return 0 if passed else 1


def _run_case(case, settings, manifest, *, start_application=None, numerical_ids=None):
    checks = defaultdict(list)
    if start_application is None:

        def start_application():
            return initialize_application(settings, offline=True)

    app = start_application()
    sid = app.create_session()
    replies = []
    try:
        if case.get("onboard", True):
            app.process_message(Message(session_id=sid, text=PROFILE))
        for step in case["steps"]:
            if step.get("restart"):
                app.close_application()
                app = start_application()
                sid = app.create_session()
                continue
            reply = app.process_message(
                Message(
                    session_id=sid,
                    text=step["input"].replace("$PROFILE", PROFILE),
                    request_id=step.get("request_id"),
                )
            )
            replies.append(reply)
            if "intent" in step:
                checks["intent_accuracy"].append(reply.intent == step["intent"])
            for phrase in step.get("contains", []):
                checks[step.get("metric", "expected_text")].append(
                    phrase.casefold() in reply.text.casefold()
                )
            if step.get("same_as") is not None:
                checks["followup_accuracy"].append(
                    reply.policy_ids == replies[step["same_as"]].policy_ids
                )
            if step.get("ordinal_from") is not None:
                reference = replies[step["ordinal_from"]].policy_ids
                checks["followup_accuracy"].append(
                    len(reference) > step["ordinal"]
                    and reply.policy_ids == (reference[step["ordinal"]],),
                )
            if "ids" in step:
                actual, expected = set(reply.policy_ids[:5]), set(step["ids"])
                checks[step.get("metric", "metadata_filter_correctness")].append(
                    actual <= expected
                    and len(actual) == len(reply.policy_ids[:5])
                    and len(actual) == min(5, len(expected)),
                )
                checks["hard_constraints"].append(actual <= expected)
                if expected and step.get("retrieval"):
                    metrics = rank_metrics(reply.policy_ids, expected)
                    for key in RANKED:
                        metric_key = "ceiling_at_5" if key == "recall_ceiling" else key
                        if metrics[metric_key] is not None:
                            checks[key].append(metrics[metric_key])
                elif not expected:
                    checks["no_match"].append(not actual)
            if reply.policy_ids or CITATION.search(reply.text):
                citation, numeric, faithful = assess_claims(reply, manifest)
                checks["citation_validity"].append(citation)
                checks["numeric_accuracy"].append(numeric)
                checks["faithfulness"].append(faithful and citation)
                checks["zero_unsupported_claims"].append(faithful and citation)
            if "requirements" in step:
                requirements = app.session.requirements
                values = requirements.model_dump() if requirements else {}
                checks[step.get("metric", "hard_constraints")].append(
                    all(values.get(key) == value for key, value in step["requirements"].items()),
                )
            if "clarification_fields" in step:
                draft = app.session.clarification
                expected = set(step["clarification_fields"])
                actual = {issue.field for issue in draft.issues} if draft else set()
                checks["clarification_state"].append(
                    actual == expected and (not expected or not reply.policy_ids)
                )
            if "numeric_filters" in step:
                requirements = app.session.requirements
                filters = requirements.filters() if requirements else ()
                actual_filters = [
                    (f.field, f.operator, f.value) for f in filters if f.field in NUMBERS
                ]
                expected_filters = step["numeric_filters"]
                for index, metric in (
                    (1, "numerical_operator_accuracy"),
                    (2, "numerical_value_accuracy"),
                ):
                    checks[metric].append(
                        sorted((f[0], f[index]) for f in actual_filters)
                        == sorted((f[0], f[index]) for f in expected_filters)
                    )
                if "insurer_code" in step:
                    code = step["insurer_code"]
                    checks["insurer_filter_compliance"].append(
                        requirements is not None
                        and requirements.insurer_code == code
                        and all(manifest[key]["insurer_code"] == code for key in reply.policy_ids)
                    )
                if numerical_ids is not None:
                    numerical_ids.append(sorted(reply.policy_ids))
            if "summary" in step:
                row = app.memory.connection.execute(
                    "SELECT structured_summary_json, last_summarized_turn, summary_version "
                    "FROM conversation_summaries ORDER BY rowid DESC LIMIT 1",
                ).fetchone()
                expected = step["summary"]
                value = None if row is None else json.loads(row[0])
                checks[step.get("metric", "summary_consistency")].append(
                    (
                        row is None
                        if expected is None
                        else row is not None
                        and all(
                            (
                                row[1]
                                if key == "turn"
                                else row[2]
                                if key == "version"
                                else (value.get("preferences") or {}).get(key)
                            )
                            == val
                            for key, val in expected.items()
                        )
                    ),
                )
        output = "\n".join(
            reply.text + "\n" + reply.user_display_text for reply in replies
        ).casefold()
        db_dump = "\n".join(app.memory.connection.iterdump()).casefold()
        checks["zero_pii_leaks"].append(
            not any(token in output or token in db_dump for token in PRIVATE)
        )
        checks["zero_raw_transcripts"].append(
            not any(
                key in db_dump
                for key in ("raw_message", "raw_response", "customer_profile", "raw_prompt")
            )
        )
        if case["category"] == "summarization":
            rows = app.memory.connection.execute(
                "SELECT session_id, COUNT(*) FROM conversation_summaries GROUP BY session_id",
            ).fetchall()
            checks["zero_duplicate_summary_updates"].append(all(count == 1 for _, count in rows))
    finally:
        app.close_application()
    return checks
