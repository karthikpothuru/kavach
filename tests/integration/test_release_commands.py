import json
from pathlib import Path

from insurance_poc.__main__ import main

ROOT = Path(__file__).resolve().parents[2]


def test_evaluate_against_all_independent_golden_cases(config, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    monkeypatch.setenv("DATASET__PATH", str(config.dataset.path))
    monkeypatch.setenv("EVALUATION__DATASET_PATH", str(ROOT / "evals/golden_dataset.json"))
    monkeypatch.setenv("OBSERVABILITY__LOG_LEVEL", "WARNING")
    assert main(["evaluate"]) == 0
    result = json.loads((tmp_path / "evals/reports/offline-evaluation.json").read_text())
    assert result["unique_scenarios"] >= 60
    assert result["executions"] == result["passed_executions"] == 2 * result["unique_scenarios"]
    assert result["metrics"]["hard_constraints"] == 1
    assert result["metrics"]["zero_pii_leaks"] == 1


def test_benchmark_command_uses_isolated_memory(config, monkeypatch, tmp_path):
    from insurance_poc import benchmark

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATASET__PATH", str(config.dataset.path))
    monkeypatch.setattr(benchmark, "ITERATIONS", 2)
    assert main(["benchmark"]) == 0
    report = json.loads((tmp_path / "evals/reports/benchmark.json").read_text())
    assert set(report["results"]) == {"chroma", "faiss"}
    assert report["dataset_size"] == 60
    assert report["results"]["faiss"]["response_with_summary"]["samples"] == 2
    assert not config.memory.long_term.database_path.exists()
