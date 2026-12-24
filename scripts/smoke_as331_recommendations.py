"""Verify the AS-7 registration and recommendation conversation in Windows Chromium."""

import argparse
from base64 import b64decode
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from scripts.smoke_v32_browser import browser_process, port, request, wait


def screenshot(browser, directory, name):
    image = browser.call("Page.captureScreenshot", format="png")
    (directory / f"{name}.png").write_bytes(b64decode(image["data"]))


def enter_registration(browser):
    fields = {
        "customer_first": "Demo",
        "customer_last": "Applicant",
        "customer_phone": "9000000000",
        "customer_email": "demo@example.test",
    }
    for key, value in fields.items():
        browser.enter(f".st-key-{key} input", value)
        browser.key("Tab", "Tab", 9)
    assert browser.evaluate("""(() => {
        const segment = document.querySelector('.st-key-customer_dob [role="spinbutton"]');
        if (!segment) return false;
        segment.focus();
        const clipboardData = new DataTransfer();
        clipboardData.setData("text", "1991/12/16");
        segment.dispatchEvent(new ClipboardEvent("paste", {clipboardData, bubbles: true, cancelable: true}));
        return true;
    })()""")
    browser.key("Tab", "Tab", 9)
    browser.click("Save profile")
    browser.text("Customer profile registered successfully.")


def send(browser, text, expected):
    browser.enter('textarea[placeholder="Ask about a policy"]', text)
    browser.key("Enter", "Enter", 13)
    wait(
        lambda: browser.evaluate(
            "Array.from(document.querySelectorAll('[data-testid=stChatMessage]')).at(-2)"
            f"?.innerText.includes({json.dumps(expected)})"
        ),
        expected,
        seconds=75,
    )


def run(directory, executable):
    directory.mkdir(parents=True)
    root = Path.cwd()
    runtime = directory / "runtime"
    origin = f"http://127.0.0.1:{port()}/"
    environment = os.environ | {
        "PYTHONPATH": str(root / "src"),
        "KAVACH_RUNTIME": str(runtime),
        "KAVACH_PROVIDER_MODE": "live",
        "KAVACH_PROVIDER_CONFIG": str(root / "config/kavach-ollama.example.yaml"),
        "KAVACH_OBSERVABILITY_CONFIG": str(root / "config/kavach-observability.example.yaml"),
        "ANONYMIZED_TELEMETRY": "False",
    }
    server = chrome = browser = None
    with (directory / "startup.log").open("wb") as logs:
        try:
            server = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streamlit",
                    "run",
                    "src/kavach/ui.py",
                    "--server.headless=true",
                    "--server.address=127.0.0.1",
                    f"--server.port={origin.split(':')[-1].strip('/')}",
                    "--browser.gatherUsageStats=false",
                ],
                env=environment,
                stdout=logs,
                stderr=logs,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            wait(lambda: request(origin + "_stcore/health"), "Customer Portal health")
            chrome, browser = browser_process(executable, directory / "browser", origin, logs)
            browser.call(
                "Emulation.setDeviceMetricsOverride",
                width=1350,
                height=1150,
                deviceScaleFactor=1,
                mobile=False,
            )
            browser.text("Save profile")
            enter_registration(browser)
            browser.text("Preliminary matches based on your profile.")
            assert not browser.evaluate(
                "document.body.innerText.includes('Complete the available form below.')"
            )
            assert not browser.evaluate(
                "document.body.innerText.includes('Registered synthetic profile')"
            )
            screenshot(browser, directory, "01-registration-recommendations")
            send(browser, "please share policy based on my profile", "Here are preliminary matches")
            screenshot(browser, directory, "02-profile-based-request")
            send(browser, "ulip", "Enquiry only")
            screenshot(browser, directory, "03-ulip-short-reply")
            send(browser, "Recommend ULIP or pure term", "Which type of insurance")
            send(browser, "ulip", "Enquiry only")
            assert browser.evaluate(
                """Array.from(document.querySelectorAll('[data-testid=stChatMessage]')).at(-2)
                   .innerText.match(/Select |View policy details/)"""
            )
            assert not browser.evaluate(
                "document.body.innerText.includes('Try a policy search, comparison, or a quote request.')"
            )
            screenshot(browser, directory, "04-ulip-clarification")
            browser.click("Agent Execution Monitor", "summary")
            browser.text("External tracing · disabled")
            assert browser.evaluate(
                """document.body.innerText.split('Customer profile registered successfully.').length === 2"""
            )
            with sqlite3.connect(
                (runtime / "kavach_memory.db").as_uri() + "?mode=ro", uri=True
            ) as db:
                turns = [
                    json.loads(row[0])
                    for row in db.execute(
                        "SELECT json_extract(data, '$.response') FROM chat_turns ORDER BY rowid"
                    )
                ]
            registration = [turn for turn in turns if turn.get("recommendation_preview")]
            assert (
                len(registration) == 1
                and 1 <= len(registration[0]["recommendation_preview"]["products"]) <= 5
            )
            recommendations = [
                turn["component"]["products"]
                for turn in turns
                if turn["component"]["kind"] == "RECOMMENDATIONS"
            ]
            assert len(recommendations) == 3 and len(recommendations[0]) <= 5
            assert all(
                item["policy_type"] == "ulip"
                and not item["available_for_purchase"]
                and item["indicative_premium"] is None
                for matches in recommendations[1:]
                for item in matches
            )
            trace = []
            for line in (runtime / "execution.jsonl").read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                if row["node_id"] in {
                    "register_profile",
                    "registration_preview",
                    "recommendation",
                    "needs_assessment",
                }:
                    trace.append(
                        {
                            **{
                                key: row[key]
                                for key in ("agent_id", "node_id", "event_type", "status")
                            },
                            **{
                                key: row["attributes"][key]
                                for key in (
                                    "results",
                                    "considered",
                                    "missing",
                                    "evidence_source",
                                    "explanation_source",
                                )
                                if key in row["attributes"]
                            },
                        }
                    )
            assert sum(row["node_id"] == "registration_preview" for row in trace) == 1
            assert sum(row["node_id"] == "recommendation" for row in trace) == 3
            assert any(row.get("evidence_source") == "VECTOR" for row in trace)
            summary = {
                "status": "PASS",
                "provider": "ollama",
                "models": ["qwen2.5:7b", "nomic-embed-text"],
                "registration_previews": len(registration),
                "follow_up_counts": [len(items) for items in recommendations],
                "trace": trace,
            }
            (directory / "sanitized-evidence.json").write_text(
                json.dumps(summary, indent=2) + "\n", encoding="utf8"
            )
            print(json.dumps(summary))
        finally:
            if browser:
                browser.ws.close()
            for process in (chrome, server):
                if process and process.poll() is None:
                    process.terminate()
                    process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--browser", type=Path, required=True)
    options = parser.parse_args()
    run(options.run.resolve(), options.browser)


if __name__ == "__main__":
    main()
