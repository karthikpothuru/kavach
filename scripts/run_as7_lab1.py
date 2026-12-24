"""Run the inherited Lab 1 deterministic evaluation in a fresh output directory."""

import argparse
import json
import os
from pathlib import Path

from insurance_poc.config import Settings
from insurance_poc.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    source = Path(__file__).resolve().parents[1]
    settings = Settings(_env_file=None)
    settings.dataset.path = source / "data/synthetic_insurance_policies_manifest.csv"
    settings.evaluation.dataset_path = source / "evals/golden_dataset.json"
    output.mkdir(parents=True)
    (output / "docs").mkdir()
    original = Path.cwd()
    try:
        os.chdir(output)
        status = evaluate(settings)
        report = json.loads(
            Path("evals/reports/offline-evaluation.json").read_text(encoding="utf-8")
        )
    finally:
        os.chdir(original)
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("executions", "passed_executions", "unique_scenarios", "passed")
            }
        )
    )
    return status


if __name__ == "__main__":
    raise SystemExit(main())
