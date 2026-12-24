"""Loopback-only validation. Report aggregates, never span contents."""

from http.client import HTTPConnection
import json
from pathlib import Path
from time import perf_counter_ns, sleep
from statistics import median, quantiles
from collections import Counter

from kavach.telemetry import Observation, configure, new_lifecycle
from kavach.local_spans import PROJECT


def fetch():
    cursor = None
    while True:
        client = HTTPConnection("127.0.0.1", 6006, timeout=8)
        try:
            url = f"/v1/projects/{PROJECT}/spans?limit=1000"
            if cursor:
                from urllib.parse import quote

                url += "&cursor=" + quote(cursor, safe="")
            client.request("GET", url)
            response = client.getresponse()
            assert response.status == 200
            page = json.load(response)
        finally:
            client.close()
        yield from page["data"]
        cursor = page.get("next_cursor")
        if not cursor:
            break


def benchmark():
    result = {}
    reference = new_lifecycle()
    for mode in ["disabled", "phoenix"]:
        env = (
            {}
            if mode == "disabled"
            else {
                "KAVACH_TRACE_SYNTHETIC": "true",
                "KAVACH_OBSERVABILITY_CONFIG": "config/kavach-phoenix.example.yaml",
            }
        )
        adapter = configure(env, runtime=Path("artifacts/benchmark").resolve())
        assert adapter.enabled == (mode == "phoenix")
        timings = []
        for _ in range(80):
            t = perf_counter_ns()
            adapter.emit(Observation(reference, "supervisor", "dispatch", "node_end", "ok"))
            timings.append((perf_counter_ns() - t) / 1000)
            sleep(0.012)
        adapter.close()
        result[mode] = dict(
            adapter.health(),
            p50_us=median(timings),
            p95_us=quantiles(timings, n=100, method="inclusive")[94],
        )
    sleep(2)
    matches = [r for r in fetch() if r["attributes"].get("session.id") == reference]
    assert len(matches) == 80 and len({r["context"]["trace_id"] for r in matches}) == 80
    assert all(r["attributes"]["kavach.event_id"] == r["context"]["trace_id"] for r in matches)
    print(json.dumps(result))


def summary():
    rows = list(fetch())
    assert len(rows) == len({r["context"]["span_id"] for r in rows})
    attrs = [r["attributes"] for r in rows]
    assert all("kavach.event_id" in a and "session.id" in a for a in attrs)

    def counts(key):
        return Counter(a[key] for a in attrs if key in a)

    sessions = {}
    for r in rows:
        a = r["attributes"]
        sessions.setdefault(a["session.id"], set()).add(a["kavach.run"])
    print(
        json.dumps(
            dict(
                received=len(rows),
                names=Counter(r["name"] for r in rows),
                agents=counts("kavach.agent"),
                gates=counts("kavach.gate"),
                outcomes=counts("kavach.outcome"),
                versions=counts("kavach.version"),
                models=counts("kavach.model"),
                sessions=len(sessions),
                shared=sum(len(x) > 1 for x in sessions.values()),
                runs=len(counts("kavach.run")),
                kinds=Counter(r["span_kind"] for r in rows),
                attributes=sorted(set().union(*(a.keys() for a in attrs))),
            )
        )
    )


if __name__ == "__main__":
    import sys

    if "--benchmark" in sys.argv:
        benchmark()
    else:
        summary()
