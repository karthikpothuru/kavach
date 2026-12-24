"""Drive independent local customer and reviewer Streamlit processes in Chromium."""

import argparse
from base64 import b64decode
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from secrets import token_hex
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import urlopen
from websocket import create_connection

from kavach.controller import Controller, command_from_view, provider_settings
from kavach.repository import unique_id


def port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait(check, label, seconds=40):
    end = monotonic() + seconds
    while monotonic() < end:
        result = check()
        if result:
            return result
        sleep(0.15)
    raise RuntimeError(f"Timed out waiting for {label}")


def request(url):
    try:
        with urlopen(url, timeout=1) as response:
            return response.read()
    except OSError:
        return None


class Browser:
    def __init__(self, ws):
        self.ws = create_connection(ws, timeout=12, suppress_origin=True)
        self.command_id = 0

    def call(self, method, **params):
        self.command_id += 1
        self.ws.send(json.dumps({"id": self.command_id, "method": method, "params": params}))
        while True:
            result = json.loads(self.ws.recv())
            if result.get("id") == self.command_id:
                if "error" in result:
                    raise RuntimeError(f"Browser command failed: {method}")
                return result.get("result", {})

    def evaluate(self, expression):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError("The browser interaction failed.")
        return result["result"].get("value")

    def text(self, value):
        wait(lambda: self.evaluate(f"document.body.innerText.includes({json.dumps(value)})"), value)

    def click(self, value, selector="button"):
        wait(
            lambda: self.evaluate(
                "(() => {const e=[...document.querySelectorAll("
                + json.dumps(selector)
                + ")].find(x=>x.innerText.trim().split('\\n').at(-1)==="
                + json.dumps(value)
                + " && !x.disabled && x.getClientRects().length);if(!e)return false;e.click();return true})()"
            ),
            value,
        )

    def key(self, key, code, number):
        for state in ("keyDown", "keyUp"):
            self.call(
                "Input.dispatchKeyEvent",
                type=state,
                key=key,
                code=code,
                windowsVirtualKeyCode=number,
            )

    def enter(self, selector, value):
        wait(
            lambda: self.evaluate(
                "(() => {const e=document.querySelector("
                + json.dumps(selector)
                + ");if(!e||!e.getClientRects().length)return false;e.focus();return document.activeElement===e})()"
            ),
            "input",
        )
        self.call("Input.insertText", text=value)
        if selector == 'input[type="password"]':
            self.key("Tab", "Tab", 9)


def visual_check(browser, directory, label):
    for width in (1440, 1024, 390):
        browser.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=960,
            deviceScaleFactor=1,
            mobile=False,
        )
        wait(lambda: browser.evaluate(f"innerWidth === {width}"), "viewport")
        if width == 390 and label.startswith("customer"):
            browser.evaluate(
                'document.querySelector("[data-testid=stSidebarCollapseButton] button")?.click()'
            )
            wait(
                lambda: browser.evaluate(
                    'document.querySelector("[data-testid=stSidebar]").getBoundingClientRect().right <= 1'
                ),
                "dismissed mobile sidebar",
            )
        sleep(0.35)
        assert browser.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        assert browser.evaluate('document.querySelector("h1").getBoundingClientRect().width > 0')
        if width == 390:
            browser.evaluate("document.activeElement.blur()")
            for _ in range(4):
                browser.key("Tab", "Tab", 9)
                if browser.evaluate(
                    'document.activeElement !== document.body && document.activeElement.matches(":focus-visible")'
                ):
                    break
            else:
                raise AssertionError(f"No keyboard focus was exposed for {label} at {width}px.")
        data = browser.call("Page.captureScreenshot", format="png")["data"]
        (directory / f"{label}-{width}.png").write_bytes(b64decode(data))
    browser.call("Emulation.clearDeviceMetricsOverride")
    if label == "customer-registration":
        browser.evaluate('document.querySelector("[data-testid=stExpandSidebarButton]")?.click()')


def seed(app, *, refer=True):
    thread, token = app.new_chat()

    def action(kind, payload=None, **fields):
        event = {
            "kind": kind,
            **fields,
            "command": command_from_view(thread, app.controls(token, thread), unique_id()),
        }
        if payload is not None:
            event["payload"] = payload
        result = app.handle(token, thread, event)
        if result.component.kind == "ERROR_CARD":
            raise RuntimeError(f"Fixture failed at {kind}: {result.component.code}")
        return result

    action(
        "profile",
        {
            "first_name": "Demo",
            "last_name": "Applicant",
            "dob": f"{datetime.now(timezone.utc).year - 40}-01-01",
            "phone": "9000000000",
            "email": "demo@example.test",
            "country": "India",
        },
    )
    product = app.enquiry.product("NTL-PURE-106")
    action("select", {"product_id": product.doc_id, "product_version": product.version})
    quote = action(
        "quote",
        {
            "product_id": product.doc_id,
            "product_version": product.version,
            "coverage": product.coverage,
            "term_years": product.term_years,
            "frequency": "monthly",
        },
    ).component.details["quote"]
    action(
        "proposal",
        {
            "quote_id": quote["id"],
            "nominees": [{"name": "Demo Nominee", "relationship": "Spouse", "share": "100"}],
            "declarations_confirmed": True,
            "requires_review": refer,
        },
    )
    assert action("submit").component.gate["gate"] == ("REVIEW" if refer else "G01")
    return thread, token


def browser_process(executable, path, origin, logs):
    path.mkdir()
    process = subprocess.Popen(
        [
            str(executable),
            "--headless=new",
            "--no-first-run",
            "--disable-background-networking",
            "--disable-extensions",
            "--disable-sync",
            "--remote-debugging-port=0",
            f"--user-data-dir={path}",
            origin,
        ],
        stdout=logs,
        stderr=logs,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    active = path / "DevToolsActivePort"
    def debug_port_ready():
        try:
            lines = active.read_text(encoding="utf-8").splitlines()
            return lines[0] if len(lines) >= 2 and lines[0].isdigit() else None
        except (FileNotFoundError, PermissionError):
            # Chromium holds an exclusive Windows handle while publishing this file.
            return None

    try:
        debug_port = wait(debug_port_ready, "browser debug port")

        def page():
            data = request(f"http://127.0.0.1:{debug_port}/json/list")
            if data:
                return next((item for item in json.loads(data)
                             if item["type"] == "page" and item["url"].startswith(origin)), None)

        tab = wait(page, "browser tab")
        return process, Browser(tab["webSocketDebuggerUrl"])
    except Exception:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--browser", type=Path, required=True)
    parser.add_argument("--provider-config", type=Path)
    parser.add_argument("--restart-pending", action="store_true")
    parser.add_argument(
        "--visual", action="store_true", help="Save synthetic screenshots at three widths."
    )
    parser.add_argument(
        "--scenario",
        choices=("approve", "reject", "request_info", "no_referral"),
        default="approve",
    )
    options = parser.parse_args()
    if options.restart_pending and options.scenario == "no_referral":
        parser.error("--restart-pending requires a referral scenario")
    run = options.run.resolve()
    run.mkdir(parents=True)
    runtime = run / "runtime"
    provider = provider_settings(options.provider_config)
    app = Controller(runtime, offline=options.provider_config is None, settings=provider)
    handles = []
    try:
        thread, resume_credential = seed(app, refer=options.scenario != "no_referral")
        if options.provider_config:
            question = app.handle(
                resume_credential,
                thread,
                {
                    "kind": "text",
                    "event_id": unique_id(),
                    "text": "What is the grace period for NTL-PURE-106?",
                },
            )
            assert "NTL-PURE-106" in {citation.doc_id for citation in question.citations}
        key = token_hex(32)
        child_env = os.environ | {
            "PYTHONPATH": str(Path("src").resolve()),
            "KAVACH_RUNTIME": str(runtime),
            "KAVACH_REVIEWER_KEY": key,
            "KAVACH_REVIEW_POLL_SECONDS": "2",
            "ANONYMIZED_TELEMETRY": "False",
            "KAVACH_PROVIDER_MODE": "live" if options.provider_config else "offline",
        }
        if options.provider_config:
            child_env["KAVACH_PROVIDER_CONFIG"] = str(options.provider_config.resolve())
        else:
            child_env.pop("KAVACH_PROVIDER_CONFIG", None)
        with (run / "startup.log").open("wb") as logs:
            apps = {"customer": ("ui", port()), "reviewer": ("reviewer_ui", port())}
            origins = {name: f"http://127.0.0.1:{chosen}/" for name, (_, chosen) in apps.items()}

            def start_app(name):
                module, chosen = apps[name]
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "streamlit",
                        "run",
                        f"src/kavach/{module}.py",
                        "--server.headless=true",
                        "--server.address=127.0.0.1",
                        f"--server.port={chosen}",
                        "--browser.gatherUsageStats=false",
                    ],
                    stdout=logs,
                    stderr=logs,
                    env=child_env,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
                handles.append(process)
                wait(lambda: request(origins[name] + "_stcore/health"), name + " health")
                return process

            servers = {name: start_app(name) for name in apps}
            browsers = {}
            for name, origin in origins.items():
                process, browsers[name] = browser_process(options.browser, run / name, origin, logs)
                handles.append(process)
            customer, reviewer = browsers["customer"], browsers["reviewer"]

            def resume_customer():
                customer.text("KAVACH")
                customer.click("Resume", "summary")
                customer.enter('input[type="password"]', resume_credential)
                customer.click("Resume latest conversation")

            if options.visual:
                customer.text("Save profile")
                reviewer.text("Sign in")
                visual_check(customer, run, "customer-registration")
                visual_check(reviewer, run, "reviewer-sign-in")
            resume_customer()
            if options.scenario != "no_referral":
                customer.text("Your proposal is under review.")
            if options.restart_pending:
                before = app.review_status(resume_credential, thread)
                assert before["status"] == "pending"
                for process in servers.values():
                    process.terminate()
                    process.wait(timeout=10)
                for name in apps:
                    start_app(name)
                    browsers[name].call("Page.reload")
                resume_customer()
                customer.text("Your proposal is under review.")
                assert app.review_status(resume_credential, thread) == before
            draft = "How does term insurance work?"
            chat_selector = 'textarea[placeholder="Ask about a policy"]'
            customer.enter(chat_selector, draft)
            wait(
                lambda: customer.evaluate(
                    f"document.querySelector({json.dumps(chat_selector)})?.value"
                )
                == draft,
                "unsubmitted chat draft",
            )
            reviewer.enter('input[type="password"]', key)
            reviewer.click("Sign in")
            reviewer.text("Pending proposals")
            if options.visual:
                visual_check(customer, run, "customer-resumed")
                visual_check(reviewer, run, "reviewer-queue")
            elapsed = None
            if options.scenario != "no_referral":
                action_label, expected = {
                    "approve": ("Approve", "Review approved. Please confirm your proposal."),
                    "reject": ("Reject", "Underwriting declined this proposal"),
                    "request_info": (
                        "Request additional information",
                        "Additional information requested",
                    ),
                }[options.scenario]
                reviewer.click("Open NTL-PURE-106")
                reviewer.click(action_label, "label")
                if options.scenario != "approve":
                    reviewer.enter(
                        "textarea",
                        "Confirm the coverage objective."
                        if options.scenario == "request_info"
                        else "Coverage review declined.",
                    )
                wait(
                    lambda: reviewer.evaluate(
                        "(() => {const e=document.querySelector('input[type=checkbox]');if(!e)return false;e.click();return true})()"
                    ),
                    "decision confirmation",
                )
                started = monotonic()
                reviewer.click("Submit reviewer decision")
                customer.text(expected)
                elapsed = round(monotonic() - started, 2)
            else:
                reviewer.text("No reviews match the current view.")
            assert (
                customer.evaluate(f"document.querySelector({json.dumps(chat_selector)}).value")
                == draft
            )
            if options.scenario in {"approve", "no_referral"}:
                for button in (
                    "Approve",
                    "Accept consent",
                    "Authorize mock purchase",
                    "Run authorized mock payment",
                    "Issue synthetic policy",
                    "Generate certificate",
                ):
                    customer.click(button)
                customer.text("Download training certificate")
                assert not customer.evaluate(
                    'document.body.innerText.includes("Ask about issued policy wording")'
                )
                assert customer.evaluate(
                    f"document.querySelectorAll({json.dumps(chat_selector)}).length === 1"
                )
                customer.evaluate(f"document.querySelector({json.dumps(chat_selector)}).select()")
                customer.enter(chat_selector, "What is the grace period?")
                customer.key("Enter", "Enter", 13)
                customer.text("Here is the wording saved with your issued policy.")
                if options.visual:
                    visual_check(customer, run, "customer-issued")
            elif options.scenario == "request_info":
                customer.enter('[data-testid="stTextArea"] textarea', "Family income protection.")
                customer.click("Submit response for reassessment")
                customer.text("Your proposal is under review.")
                assert app.review_status(resume_credential, thread)["round"] == 2
            else:
                assert not customer.evaluate(
                    "[...document.querySelectorAll('button')].some(b=>b.innerText.trim()==='Approve' && !b.disabled)"
                )
            with app.repository.read() as db:
                if options.restart_pending:
                    assert db.execute("SELECT count(*) FROM review_decisions").fetchone()[0] == 1
                counts = {
                    "customer_approvals": db.execute(
                        "SELECT count(*) FROM approvals WHERE gate IN ('G01','G02','G03')"
                    ).fetchone()[0],
                    "payments": db.execute(
                        "SELECT count(*) FROM payments WHERE status='SUCCESS'"
                    ).fetchone()[0],
                    "policies": db.execute("SELECT count(*) FROM policies").fetchone()[0],
                    "certificates": db.execute("SELECT count(*) FROM certificates").fetchone()[0],
                }
            assert counts == (
                {"customer_approvals": 3, "payments": 1, "policies": 1, "certificates": 1}
                if options.scenario in {"approve", "no_referral"}
                else dict.fromkeys(counts, 0)
            )
            print(
                json.dumps(
                    {
                        "status": "PASS",
                        "provider": provider.llm.provider if options.provider_config else "offline",
                        "scenario": options.scenario,
                        "indexed_policies": app.enquiry.ingestion.report.indexed_count,
                        "embedding_dimensions": app.enquiry.ingestion.report.dimensions,
                        "llm_model": provider.llm.model if options.provider_config else None,
                        "embedding_model": provider.embedding.model
                        if options.provider_config
                        else None,
                        "customer_automatic_update_seconds": elapsed,
                        "draft_preserved": True,
                        "issued_chat_verified": options.scenario in {"approve", "no_referral"},
                        "visual_widths": [1440, 1024, 390] if options.visual else [],
                        "provider_grounded_enquiry": bool(options.provider_config),
                        "isolated_apps": True,
                        "pending_restart_recovered": options.restart_pending,
                        "ledger": counts,
                    }
                )
            )
            for browser in browsers.values():
                browser.ws.close()
    finally:
        app.close()
        for process in reversed(handles):
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


if __name__ == "__main__":
    main()
