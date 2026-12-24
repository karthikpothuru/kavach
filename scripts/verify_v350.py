"""Run every collected offline node exactly once with isolated pytest temporary roots."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET


def run(output):
    output = output.resolve()
    output.mkdir(parents=True)
    base = [sys.executable, "-m"]
    env = os.environ | {
        "PYTHONUTF8": "1",
        "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false",
        "ANONYMIZED_TELEMETRY": "False",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        "KAVACH_TRACE_APPROVED_ENDPOINT": "",
        "LANGFUSE_TRACING_ENABLED": "false",
        "OTEL_SDK_DISABLED": "true",
    }
    for name in (
        "INSURANCE_RUN_LIVE",
        "INSURANCE_ALLOW_CLOUD",
        "KAVACH_RUNTIME",
        "PYTHONPATH",
        "KAVACH_PROVIDER_CONFIG",
        "KAVACH_OBSERVABILITY_CONFIG",
        "KAVACH_TRACE_SYNTHETIC",
    ):
        env.pop(name, None)

    def collect(mark):
        lines = (
            subprocess.check_output(base + ["pytest", "--collect-only", "-q", "-m", mark], env=env)
            .decode("utf8")
            .splitlines()
        )
        nodes = [s for s in lines if s.startswith("tests/") and "::" in s]
        assert len(set(nodes)) == len(nodes) and nodes
        return nodes

    nodes = collect("not live")
    live = collect("live")
    assert not set(nodes) & set(live)
    (output / "inventory.json").write_text(json.dumps({"offline": nodes, "live": live}, indent=2))
    groups = [[] for _ in range(6)]
    lifecycle = 0
    for node in nodes:
        if "test_v340_lifecycle_golden.py" in node:
            group = lifecycle % 3
            lifecycle += 1
        elif "tests/kavach/" not in node or "test_as" in node:
            group = 3
        elif "test_v34" in node or "test_v35" in node:
            group = 4
        else:
            group = 5
        groups[group].append(node)
    assert lifecycle == 480

    def execute(index):
        listing = output / f"nodes{index}.txt"
        listing.write_text("\n".join(groups[index]), encoding="utf8")
        args = base + [
            "pytest",
            "-q",
            "--tb=short",
            "-m",
            "not live",
            f"@{listing}",
            "-o",
            "junit_family=legacy",
            f"--basetemp={output}/tmp{index}",
            f"--junitxml={output}/{index}.xml",
            "--cov=insurance_poc",
            "--cov=kavach",
            "--cov-report=",
        ]
        with (output / f"{index}.log").open("wb") as log:
            result = subprocess.run(
                args,
                env=env | {"COVERAGE_FILE": str(output / f".coverage.{index}")},
                stdout=log,
                stderr=log,
            )
        print(index, result.returncode, flush=True)
        return result.returncode

    with ThreadPoolExecutor(int(os.environ.get("KAVACH_TEST_WORKERS", "6"))) as pool:
        codes = list(pool.map(execute, range(6)))
    merged = ET.Element("testsuites")
    counts = Counter()
    for index in range(6):
        root = ET.parse(output / f"{index}.xml").getroot()
        cases = list(root.iter("testcase"))
        assert len(cases) == len(groups[index]), (index, len(cases), len(groups[index]))
        for case in cases:
            counts[
                next(
                    (s for s in ("error", "failure", "skipped") if case.find(s) is not None),
                    "passed",
                )
            ] += 1
        merged.extend(root)
    ET.ElementTree(merged).write(output / "all.xml", encoding="utf8")
    env["COVERAGE_FILE"] = str(output / ".coverage")
    subprocess.run(base + ["coverage", "combine", "--keep", str(output)], env=env, check=True)
    subprocess.run(
        base + ["coverage", "json", "-o", str(output / "coverage.json")], env=env, check=True
    )
    cov = json.loads((output / "coverage.json").read_text())["totals"]["percent_covered"]
    report = dict(
        counts, coverage=cov, deselected=len(live), offline=len(nodes), lifecycle=lifecycle
    )
    print(report)
    (output / "result.json").write_text(json.dumps(report, indent=2))
    return int(any(codes) or cov < 91.29008746355684)


if __name__ == "__main__":
    raise SystemExit(run(Path(sys.argv[1])))
