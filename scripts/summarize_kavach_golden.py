"""Produce the evidence summary from the executed golden JUnit file."""

import argparse
from collections import Counter
import json
from pathlib import Path
from xml.etree import ElementTree

from evals.kavach_golden import COUNTS, catalogue


def summarize(path: Path):
    expected = {case.id: case for case in catalogue()}
    report = ElementTree.parse(path)
    observed = {}
    for element in report.iter("testcase"):
        props = {
            p.attrib["name"]: p.attrib["value"] for p in element.findall("properties/property")
        }
        if "scenario" not in props:
            continue
        identifier = props["scenario"]
        if identifier not in expected or identifier in observed:
            raise ValueError("Unknown or duplicated golden scenario evidence.")
        category = expected[identifier].category
        if props["category"] != category:
            raise ValueError("JUnit category does not match the independently specified catalogue.")
        observed[identifier] = next(
            (
                status
                for status in ("failure", "error", "skipped")
                if element.find(status) is not None
            ),
            "passed",
        )
    by_category = {name: Counter() for name in COUNTS}
    critical_failed = []
    for identifier, case in expected.items():
        result = observed.get(identifier, "not_run")
        by_category[case.category][result] += 1
        if case.critical and result != "passed":
            critical_failed.append(identifier)
    routing = by_category["routing"]
    return {
        "catalogue": len(expected),
        "observed": len(observed),
        "passed": sum(status == "passed" for status in observed.values()),
        "categories": {
            name: {"expected": COUNTS[name], **dict(result)} for name, result in by_category.items()
        },
        "routing_accuracy": routing["passed"] / COUNTS["routing"],
        "critical_failures": critical_failed,
        "nonpassing": [
            {"id": case, "status": observed.get(case, "not_run")}
            for case in expected
            if observed.get(case) != "passed"
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("xml", type=Path)
    parser.add_argument("json", type=Path)
    opts = parser.parse_args()
    result = summarize(opts.xml)
    opts.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return int(
        result["observed"] != result["catalogue"]
        or bool(result["critical_failures"])
        or result["routing_accuracy"] < 0.95
    )


if __name__ == "__main__":
    raise SystemExit(main())
