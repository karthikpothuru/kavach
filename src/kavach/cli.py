"""CLI and JSON event input for the shared KAVACH controller."""

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from kavach.controller import Controller, command_from_view, provider_settings
from kavach.domain import BusinessError
from kavach.repository import unique_id


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="KAVACH synthetic training chat")
    parser.add_argument("--runtime", type=Path, default=Path("runtime"))
    parser.add_argument("--provider-config", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    settings = provider_settings(args.provider_config)
    app = Controller(args.runtime, offline=not args.live, settings=settings)
    thread, token = app.new_chat()
    output("Training simulator. Type a question or a JSON action. Enter /state for controls.")
    try:
        while True:
            try:
                line = input("KAVACH> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if line == "/quit":
                break
            if line == "/state":
                output(json.dumps(app.controls(token, thread), indent=2))
                continue
            try:
                if line.startswith("{"):
                    command = json.loads(line)
                    if command["kind"] not in {"approval", "text"} and "command" not in command:
                        command["command"] = command_from_view(
                            thread, app.controls(token, thread), unique_id()
                        )
                else:
                    command = {"kind": "text", "event_id": unique_id(), "text": line}
                output(app.handle(token, thread, command).model_dump_json(indent=2))
            except (ValidationError, BusinessError, ValueError, KeyError):
                output("Invalid request. Inspect /state and submit a valid synthetic event.")
    finally:
        app.close()
    return 0


def output(text: str) -> None:
    print(text)


if __name__ == "__main__":
    raise SystemExit(main())
