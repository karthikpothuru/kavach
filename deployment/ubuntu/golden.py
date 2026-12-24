from pathlib import Path as P
import csv
import json
import sys
import xml.etree.ElementTree as ET

e = P("docs/v3.5/evidence")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def nodes(p):
    result = {}
    for x in ET.parse(p / "all.xml").iter("testcase"):
        key = x.get("classname").replace(".", "/") + ".py::" + x.get("name")
        assert key not in result and x.find("error") is None and x.find("failure") is None
        result[key] = "PASS" if x.find("skipped") is None else "SKIP"
    return result


def rows(name):
    return list(csv.DictReader((e / name).open(encoding="utf8")))


d, lab = map(P, sys.argv[1:])
now = nodes(d)
tests = read(d / "result.json")
assert (
    len(now) == 1685
    and tests["passed"] >= 1684
    and tests["lifecycle"] == 480
    and tests["coverage"] >= 90
)
lab = read(lab / "evals/reports/offline-evaluation.json")
assert len(lab["results"]) == 162 and all(x["passed"] for x in lab["results"])
labels = {"offline-evaluation.json#" + x["provider"] + "-" + x["id"] for x in lab["results"]}


def satisfied(x):
    if x in labels or now.get(x) == "PASS":
        return True
    if x.startswith("browser_") or x == "portal-approve --visual":
        return False
    raise AssertionError(x)


data = rows("GOLDEN-UNION-MAP.csv")
passed = set()
pending = set()
for r in data:
    links = r["test_evidence"].split(";")
    t = r["target_case_id"]
    if all(satisfied(k) for k in links):
        passed.add(t)
    else:
        pending.add(t)
passed -= pending
assert len(data) == 1698 and len(passed | pending) == 1187
assert len(rows("GOLDEN-SCENARIOS.csv")) == 30
assert all(r["id"] in passed for r in rows("GOLDEN-SCENARIOS.csv"))
products = rows("CATALOGUE-AUDIT.csv")
assert len(products) == 60 and all(r["lifecycle_oracle"] in passed for r in products)
print("Mapped offline goldens", len(passed), "of 1187. Pending browser checks", sorted(pending))
assert len(pending) == 3
