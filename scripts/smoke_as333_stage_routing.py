"""Exercise enquiry routing with Windows Chromium, Streamlit and Ollama."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from kavach.controller import Controller, provider_settings
from kavach.repository import unique_id
from scripts.smoke_as331_recommendations import enter_registration, screenshot
from scripts.smoke_v32_browser import browser_process, port, request, seed, wait


ELIGIBLE = "Show me eligible pure term insurance policies with a sum assured of 20 lakh and a policy term of 20 years."
PARTIAL = "Show pure term insurance policies for 20 years."
NO_MATCH = "No matching policies satisfy the current requirements."
NEEDS = "premium budget (or no budget limit)"
UNDERWRITING = "Use the underwriting control on the current proposal."


def ledger(app, token, thread):
    control = app.controls(token, thread)
    workflow = control["workflow"]
    checkpoint = app.graphs.connection
    tables = (
        "workflows",
        "quotes",
        "proposal_versions",
        "underwriting",
        "review_requests",
        "review_decisions",
        "review_intents",
        "review_responses",
        "approvals",
        "payments",
        "policies",
        "certificates",
        "events",
    )
    with app.repository.connection() as db:
        digests = {
            table: sha256(
                repr(
                    [tuple(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY rowid")]
                ).encode()
            ).hexdigest()
            for table in tables
        }
    for table in ("checkpoints", "writes"):
        digests[table] = sha256(
            repr(
                checkpoint.execute(
                    f"SELECT * FROM {table} WHERE thread_id=? ORDER BY rowid", (thread,)
                ).fetchall()
            ).encode()
        ).hexdigest()
    return {
        "state": workflow["status"],
        "version": workflow["proposal_version"],
        "revision": workflow["revision"],
        "gate": control["gate"]["gate"],
        "ledger_digests": digests,
    }


def submit(browser, memory, text, expected):
    def responses():
        with closing(sqlite3.connect(memory.as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute(
                "SELECT json_extract(data,'$.response') FROM chat_turns "
                "WHERE json_extract(data,'$.label')=? ORDER BY rowid",
                (text[:120],),
            ).fetchall()

    count = len(responses())
    browser.enter('textarea[placeholder="Ask about a policy"]', text)
    browser.key("Enter", "Enter", 13)
    wait(lambda: len(responses()) == count + 1, f"persisted response to {text}", seconds=90)
    result = json.loads(responses()[-1][0])
    assert expected in result["text"], result["text"]
    wait(
        lambda: browser.evaluate(
            "Array.from(document.querySelectorAll('[data-testid=stChatMessage]')).at(-2)"
            f"?.innerText.includes({json.dumps(expected)})"
        ),
        expected,
        seconds=90,
    )
    return result


def run(out, executable, baseline):
    out.mkdir(parents=True)
    root = Path.cwd()
    runtime = out / "runtime"
    memory = runtime / "kavach_memory.db"
    provider = root / "config/kavach-ollama.example.yaml"
    obs = root / "config/kavach-observability.example.yaml"
    env = os.environ | {
        "PYTHONPATH": str(root / "src"),
        "KAVACH_RUNTIME": str(runtime),
        "KAVACH_PROVIDER_MODE": "live",
        "KAVACH_PROVIDER_CONFIG": str(provider),
        "KAVACH_OBSERVABILITY_CONFIG": str(obs),
        "ANONYMIZED_TELEMETRY": "False",
    }
    os.environ["KAVACH_OBSERVABILITY_CONFIG"] = str(obs)
    server_port = port()
    origin = f"http://127.0.0.1:{server_port}/"
    processes = []

    def start(log):
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "src/kavach/ui.py",
                "--server.headless=true",
                "--server.address=127.0.0.1",
                f"--server.port={server_port}",
                "--browser.gatherUsageStats=false",
            ],
            env=env,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        processes.append(child)
        wait(lambda: request(origin + "_stcore/health"), "Customer Portal health")
        return child

    def ready(browser):
        def loaded():
            try:
                return browser.evaluate('document.body?.innerText.includes("Save profile")')
            except RuntimeError:
                # Chromium may replace the execution context during navigation.
                return False

        wait(loaded, "fresh Streamlit session")

    def resume(browser, token, state):
        browser.click("Resume", "summary")
        browser.enter('input[type="password"]', token)
        browser.click("Resume latest conversation")
        browser.text(state)

    app = Controller(runtime, offline=False, settings=provider_settings(provider))
    runs = []
    try:
        review, review_token = seed(app, refer=True)
        approval, approval_token = seed(app, refer=False)
        for thread, token in ((review, review_token), (approval, approval_token)):
            result = app.handle(
                token,
                thread,
                {"kind": "text", "event_id": unique_id(), "text": "Recommend pure term policies"},
            )
            assert result.component.kind == "NEEDS_ASSESSMENT"

        with (out / "startup.log").open("wb") as logs:
            server = start(logs)
            chrome, browser = browser_process(executable, out / "browser", origin, logs)
            processes.append(chrome)
            browser.call(
                "Emulation.setDeviceMetricsOverride",
                width=1410,
                height=920,
                deviceScaleFactor=1,
                mobile=False,
            )
            ready(browser)
            wait(
                lambda: browser.evaluate(
                    """Boolean(document.querySelector('.st-key-customer_dob [role="spinbutton"]'))"""
                ),
                "registration date input",
            )
            enter_registration(browser)
            submit(browser, memory, ELIGIBLE, UNDERWRITING if baseline else NO_MATCH)
            submit(browser, memory, "Recommend pure term policies", NEEDS)
            submit(browser, memory, PARTIAL, NEEDS if baseline else NO_MATCH)
            screenshot(browser, out, "01-fresh")
            runs.append({"case": "fresh", "owner_prompts_verified": 2})

            for index, (thread, token, caption) in enumerate(
                (
                    (approval, approval_token, "Approve"),
                    (review, review_token, "Your proposal is under review."),
                ),
                start=2,
            ):
                browser.call("Page.reload")
                ready(browser)
                resume(browser, token, caption)
                before = ledger(app, token, thread)
                submit(browser, memory, ELIGIBLE, UNDERWRITING if baseline else NO_MATCH)
                submit(browser, memory, PARTIAL, NEEDS if baseline else NO_MATCH)
                if not baseline:
                    submit(browser, memory, "at least 20 lakh", NO_MATCH)
                assert ledger(app, token, thread) == before
                runs.append(
                    {
                        "case": caption,
                        "state": before["state"],
                        "gate": before["gate"],
                        "proposal_version": before["version"],
                        "revision": before["revision"],
                        "ledger_and_checkpoints_unchanged": True,
                        "ledger_fingerprint": sha256(
                            json.dumps(before, sort_keys=True).encode()
                        ).hexdigest(),
                    }
                )
                # The resume entry stays hidden in the collapsed accordion.
                screenshot(browser, out, f"0{index}-active")

            server.terminate()
            server.wait(timeout=15)
            server = start(logs)
            browser.call("Page.reload")
            ready(browser)
            resume(browser, review_token, "Your proposal is under review.")
            before = ledger(app, review_token, review)
            if baseline:
                submit(browser, memory, PARTIAL, NEEDS)
            else:
                submit(browser, memory, "exactly 30 years", "NTL-PURE-106")
                summary = app.chat.summary(review_token, review, "enquiry", app.enquiry.version)
                req = summary.content["requirements"]
                assert req["term"] == 30 and req["term_operator"] == "eq"
                assert req["min_coverage"] == 2_000_000 and req["policy_type"] == "pure_term"
                comparison = submit(
                    browser, memory, "Compare NTL-PURE-106 and AML-PURE-109", "NTL-PURE-106"
                )
                assert comparison["component"]["kind"] == "COMPARISON_TABLE"
                submit(browser, memory, "Approve", "Review the pending authorized actions below.")
            assert ledger(app, review_token, review) == before
            runs.append(
                {
                    "case": "restored review after Streamlit process restart",
                    "state": before["state"],
                    "gate": before["gate"],
                    "proposal_version": before["version"],
                    "revision": before["revision"],
                    "ledger_and_checkpoints_unchanged": True,
                    "fragment_preserved_previous_criteria": not baseline,
                }
            )
            screenshot(browser, out, "04-restored")
            if not baseline:
                submit(
                    browser,
                    memory,
                    "Show pure term insurance policies for 40 years.",
                    "AML-PURE-109",
                )
                wait(
                    lambda: browser.evaluate(
                        """Array.from(document.querySelectorAll('button')).some(
                         e => ['Select AML-PURE-109','Get a quote · AML-PURE-109'].includes(e.innerText.trim()) && e.disabled)"""
                    ),
                    "disabled replacement",
                )
                assert ledger(app, review_token, review) == before
                wait(
                    lambda: browser.evaluate(
                        """(() => {
                            const target = document.querySelector(
                                '[class*="st-key-replace-"][class*="-AML-PURE-109-"] input[type="checkbox"]'
                            );
                            if (!target) return false;
                            if (!target.checked) target.click();
                            return target.checked;
                        })()"""
                    ),
                    "explicit replacement checkbox",
                )
                label = browser.evaluate(
                    """Array.from(document.querySelectorAll('button')).find(e =>
                        ['Select AML-PURE-109', 'Get a quote · AML-PURE-109'].includes(e.innerText.trim())
                    )?.innerText.trim()"""
                )
                browser.click(label)
                wait(
                    lambda: app.actions.current(review_token, review)["status"]
                    == "PROFILE_PENDING",
                    "committed proposal replacement",
                )
                current = app.controls(review_token, review)
                assert current["workflow"]["proposal_version"] == 0
                assert "gate" not in current and "quote_id" not in current
                runs.append(
                    {
                        "case": "explicit replacement after read-only searches",
                        "before": "REVIEW_PENDING",
                        "after": "PROFILE_PENDING",
                        "new_proposal_version": 0,
                        "new_gate": None,
                        "new_quote": None,
                    }
                )
                browser.text("Calculate quote")
                screenshot(browser, out, "05-confirmed-replacement")

            with closing(
                sqlite3.connect((runtime / "kavach_memory.db").as_uri() + "?mode=ro", uri=True)
            ) as db:
                oracles = [
                    json.loads(row[0])
                    for row in db.execute(
                        "SELECT json_extract(data,'$.response') FROM chat_turns "
                        "WHERE thread=? ORDER BY rowid",
                        (review,),
                    )
                ]
            for result in oracles:
                if result["component"]["kind"] in {"TEXT", "POLICY_CARDS", "COMPARISON_TABLE"}:
                    runs.append(
                        {
                            "agent": result["agent_id"],
                            "component": result["component"]["kind"],
                            "text": result["text"].split("\n\n", 1)[0],
                            "products": [
                                row["doc_id"] for row in result["component"].get("products", [])
                            ],
                        }
                    )
        print(json.dumps({"status": "PASS", "baseline": baseline, "observations": runs}, indent=2))
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
        app.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("browser", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    run(args.output.resolve(), args.browser.resolve(), args.baseline)
