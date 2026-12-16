"""Local Streamlit adapter. Browser state stores only redacted turns."""

import atexit
import os
from contextlib import suppress
from uuid import uuid4

import streamlit as st

from insurance_poc.application_service import Message
from insurance_poc.bootstrap import initialize_application
from insurance_poc.config import Settings
from insurance_poc.conversation import Intent
from insurance_poc.exceptions import ApplicationError, OwnershipError
from insurance_poc.orchestrator import WELCOME


@st.cache_resource(show_spinner=False)
def application():
    if os.environ.get("INSURANCE_WEB_OFFLINE") == "1":
        settings = Settings()
        settings.embedding.dimensions = "auto"
        app = initialize_application(settings, offline=True)
    else:
        app = initialize_application()
    atexit.register(app.close_application)
    return app


def render():
    st.title("Insurance Policy Enquiry Assistant")
    try:
        with st.spinner("Preparing local policy search"):
            app = application()
    except (ApplicationError, OSError, ValueError):
        st.error("Startup failed. Check the local provider, dataset and memory settings.")
        return
    state = st.session_state
    if "history" not in state:
        state.history = [("assistant", WELCOME)]
        state.session_id = None
    for role, text in state.history:
        with st.chat_message(role):
            if role == "user":
                st.text(text)
            else:
                st.markdown(text)
    if text := st.chat_input("Ask about a synthetic policy"):
        try:
            with st.spinner("Processing your message"):
                if state.session_id is None:
                    state.session_id = app.create_session()
                reply = app.process_message(
                    Message(session_id=state.session_id, text=text, request_id=uuid4().hex),
                )
        except OwnershipError:
            state.session_id = None
            state.history = [("assistant", WELCOME)]
            st.info(
                "The local profile is busy or the session expired. Try again when it is available."
            )
            return
        except ApplicationError:
            st.info("The conversation could not start. Check the local application status.")
            return
        if reply.intent in {Intent.RESET_SESSION, Intent.NEW_CONVERSATION} or (
            reply.intent == Intent.CLEAR_MEMORY and reply.text.startswith("Saved insurance memory")
        ):
            state.history = []
        state.history = (
            state.history + [("user", reply.user_display_text), ("assistant", reply.text)]
        )[-48:]
        if reply.session_ended:
            state.session_id = None
            state.history = [("assistant", reply.text), ("assistant", WELCOME)]
        st.rerun()


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        render()
