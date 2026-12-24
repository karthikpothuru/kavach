"""CLI and JSON event input for the shared KAVACH controller."""

import argparse
import json
from getpass import getpass
from pathlib import Path

from pydantic import ValidationError

from kavach.approvals import ACTIONS
from kavach.contracts import ApprovalCard
from kavach.controller import Controller, command_from_view, provider_settings
from kavach.domain import BusinessError
from kavach.repository import unique_id
from kavach.runtime_paths import runtime_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="KAVACH Insurance Portal")
    parser.add_argument("--runtime", type=Path)
    parser.add_argument("--provider-config", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    settings = provider_settings(args.provider_config)
    app = Controller(runtime_path(args.runtime), offline=not args.live, settings=settings)
    thread, token = app.new_chat()
    output("Register with a profile JSON action or use /resume for an owned conversation.")
    output("Use /state for controls and /credential to retrieve your resume credential.")
    output(
        "Use /decision ACTION to explicitly decide the current customer approval shown by /state."
    )
    try:
        while True:
            try:
                line = input("KAVACH> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line == "/quit":
                break
            if line == "/resume":
                credential = getpass("Resume credential: ")
                if known := app.chat.threads(credential):
                    thread, token = known[0], credential
                else:
                    output("No conversation found for that credential.")
                continue
            if line == "/credential":
                output(token)
                continue
            if line == "/state":
                state = app.controls(token, thread) | {"review": app.review_status(token, thread)}
                if gate := state.get("gate"):
                    actions = sorted(ACTIONS[gate["gate"]]) if gate["gate"] != "REVIEW" else []
                    state["gate"] = {
                        "gate": gate["gate"],
                        "proposal_version": gate["proposal_version"],
                        "actions": actions,
                    }
                output(json.dumps(state, indent=2))
                continue
            try:
                if line.startswith("/decision "):
                    action = line.removeprefix("/decision ").strip()
                    gate = app.controls(token, thread).get("gate") or app.approval_recovery(
                        token, thread
                    )
                    if not gate or gate["gate"] == "REVIEW" or action not in ACTIONS[gate["gate"]]:
                        output("Choose a permitted action for the current customer approval.")
                        continue
                    command = {
                        "kind": "approval",
                        "payload": {**gate, "event_id": unique_id(), "action": action},
                    }
                elif line.startswith("{"):
                    command = json.loads(line)
                    if command["kind"] not in {"approval", "text"} and "command" not in command:
                        command["command"] = command_from_view(
                            thread, app.controls(token, thread), unique_id()
                        )
                else:
                    command = {"kind": "text", "event_id": unique_id(), "text": line}
                reply = app.handle(token, thread, command)
                thread = reply.thread_id
                rendered = reply.model_dump(mode="json")
                if isinstance(reply.component, ApprovalCard):
                    notice = reply.component.gate
                    rendered["component"]["gate"] = {
                        field: notice[field] for field in ("gate", "proposal_version")
                    }
                output(json.dumps(rendered, indent=2))
            except (ValidationError, BusinessError, ValueError, KeyError):
                output("Invalid request. Inspect /state and submit a valid action.")
    finally:
        app.close()
    return 0


def output(text: str) -> None:
    print(text)


if __name__ == "__main__":
    raise SystemExit(main())
