"""Terminal presentation adapter."""

from collections.abc import Callable

from insurance_poc.application_service import ApplicationService, Message
from insurance_poc.orchestrator import WELCOME


def chat(
    app: ApplicationService,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> None:
    session_id = app.create_session()
    write(WELCOME)
    active = True
    try:
        while active:
            result = app.process_message(Message(session_id=session_id, text=read("You> ")))
            write(result.text)
            active = not result.session_ended
    except (EOFError, KeyboardInterrupt):
        write("Closing the conversation.")
    finally:
        if active and not app.end_session(session_id):
            write("The latest discussion could not be saved.")
