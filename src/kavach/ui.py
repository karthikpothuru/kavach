"""Single-page native Streamlit chat for the synthetic lifecycle."""

import os
from datetime import date
from pathlib import Path

import streamlit as st

from kavach.approvals import ACTIONS
from kavach.contracts import (
    AgentResponse,
    ApprovalCard,
    BusinessCard,
    ErrorCard,
    FormCard,
    ProductCard,
)
from kavach.controller import Controller, command_from_view, provider_settings
from kavach.domain import BusinessError, State
from kavach.issuance import DISCLAIMER
from kavach.purchase import PaymentMode
from kavach.repository import unique_id
from kavach.transitions import PREPAYMENT


@st.cache_resource(show_spinner=False)
def application(root: str, config: str | None, offline: bool):
    settings = provider_settings(Path(config) if config else None)
    return Controller(
        Path(root),
        offline=offline,
        settings=settings,
        reviewer_key=os.getenv("KAVACH_REVIEWER_KEY"),
    )


def render(response: AgentResponse) -> None:
    st.markdown(response.text)
    component = response.component
    if isinstance(component, ProductCard):
        rows = [
            {
                "Policy": p["doc_id"],
                "Insurer": p["insurer"],
                "Term": p["term_years"],
                "Coverage (INR)": p["coverage"],
                "UIN": p["uin"],
            }
            for p in component.products
        ]
        if component.kind == "COMPARISON_TABLE":
            st.table(rows)
        else:
            for row in rows:
                st.write(
                    f"{row['Policy']} · {row['Insurer']} · {row['Term']} years · INR {row['Coverage (INR)']:,}"
                )
    elif isinstance(component, ApprovalCard):
        gate = component.gate
        st.caption(f"Recorded control for {gate['gate']} · Proposal v{gate['proposal_version']}")
    elif isinstance(component, BusinessCard):
        d = component.details
        if component.kind == "QUOTATION_CARD":
            quote = d["quote"]
            st.write(
                f"INR {quote['installment']} per {quote['request']['frequency']} · {quote['rate_version']}"
            )
            st.caption(f"Quote valid until {quote['expires_at']}")
        elif component.kind == "UNDERWRITING_RESULT":
            st.write(d["underwriting"]["outcome"].replace("_", " ").title())
            st.table(d["underwriting"]["results"])
        else:
            if status := d.get("status"):
                st.caption(str(status).replace("_", " ").title())
            if policy := d.get("policy_id"):
                st.write(policy)
            if receipt := d.get("receipt"):
                st.write(receipt)
            if evidence := d.get("evidence"):
                for excerpt in evidence:
                    st.write(excerpt["text"])
                    st.caption(
                        f"{excerpt.get('doc_id', '')} · Page {excerpt.get('page_start') or 'CSV'}"
                    )
            for key, label in (("owned_profiles", "profiles"), ("owned_policies", "policies")):
                if key in d:
                    if d[key]:
                        st.table(d[key])
                    else:
                        st.caption(f"No owned synthetic {label} yet.")
    elif isinstance(component, ErrorCard):
        st.caption(component.code)
    elif isinstance(component, FormCard):
        st.caption("Complete the available form below.")
    for citation in response.citations:
        page = f" · p. {citation.page_start}" if citation.page_start else ""
        st.caption(f"{citation.doc_id} · {citation.uin} · {citation.insurer}{page}")


def send(app: Controller, raw: dict, *, reviewer_key: str | None = None) -> None:
    app.handle(st.session_state.token, st.session_state.thread, raw, reviewer_key=reviewer_key)
    st.rerun()


def controls(app: Controller, view: dict) -> None:
    token, thread = st.session_state.token, st.session_state.thread
    workflow = view.get("workflow")
    stage = State(workflow["status"]) if workflow else None
    serial = workflow["revision"] if workflow else 0

    def emit(kind, payload=None, **extras):
        raw = {"kind": kind, "command": command_from_view(thread, view, unique_id()), **extras}
        if payload is not None:
            raw["payload"] = payload
        send(app, raw)

    if stage is None or stage in {State.CANCELLED, State.EXPIRED, State.REVERSED}:
        candidates = sorted(app.enquiry.products)
        with st.form("select-offer"):
            product_id = st.selectbox("Catalogue policy", candidates, index=None, key="offer")
            if st.form_submit_button("Select policy", key="select_submit") and product_id:
                product = app.enquiry.product(product_id)
                emit("select", {"product_id": product.doc_id, "product_version": product.version})
        return

    if view.get("can_expire") and stage != State.QUOTATION_READY:
        st.warning("This proposal has expired.")
        if st.button("Close expired workflow", key="workflow_expire"):
            emit("expire")
        return
    if gate := view.get("gate"):
        st.caption(f"{gate['gate']} · Proposal v{gate['proposal_version']}")
        summary = app.proposals.summary(token, command_from_view_model(thread, view, unique_id()))
        show_summary(summary)
        if gate["gate"] == "G02":
            st.write(
                "I confirm the synthetic declaration and consent to continue this training workflow."
            )
        if gate["gate"] == "G03":
            st.write("I explicitly authorize the displayed simulated installment.")
        reviewer_key = (
            st.text_input("Synthetic reviewer key", type="password", key=f"review-{serial}")
            if (gate["gate"] == "REVIEW")
            else None
        )
        names = {
            "approve": "Approve",
            "reject": "Reject",
            "modify": "Modify",
            "cancel": "Cancel",
            "accept": "Accept consent",
            "decline": "Decline consent",
            "authorize": "Authorize mock purchase",
        }
        for action in sorted(ACTIONS[gate["gate"]]):
            if st.button(names[action], key=f"gate-{gate['interrupt_id']}-{action}"):
                send(
                    app,
                    {
                        "kind": "approval",
                        "payload": {**gate, "event_id": unique_id(), "action": action},
                    },
                    reviewer_key=reviewer_key,
                )
        return

    if stage in {
        State.REVIEW_PENDING,
        State.PROPOSAL_APPROVAL_PENDING,
        State.CONSENT_PENDING,
        State.PURCHASE_CONFIRMATION_PENDING,
    }:
        if st.button("Restore pending approval", key="restore_gate"):
            app.approval_recovery(token, thread)
            st.rerun()
        return

    if stage == State.PROFILE_PENDING and not workflow["customer_id"]:
        options = {item["id"]: item["label"] for item in app.proposals.profiles(token, thread)}
        if options:
            with st.form("reuse-profile"):
                selection = st.selectbox(
                    "Owned synthetic profile", list(options), format_func=options.get
                )
                if st.form_submit_button("Use profile"):
                    emit("profile", {"customer_id": selection})
        with st.form("synthetic-profile"):
            first = st.text_input("First name", key="customer_first")
            last = st.text_input("Last name", key="customer_last")
            born = st.date_input(
                "Date of birth",
                value=None,
                min_value=date(1906, 1, 1),
                max_value=date.today(),
                key="customer_dob",
            )
            phone = st.text_input("Synthetic phone", key="customer_phone")
            email = st.text_input("Synthetic email", key="customer_email")
            if st.form_submit_button("Save profile", key="profile_submit"):
                if born is None:
                    st.warning("Enter a synthetic date of birth.")
                else:
                    from pydantic import ValidationError

                    try:
                        emit(
                            "profile",
                            {
                                "first_name": first,
                                "last_name": last,
                                "dob": born.isoformat(),
                                "phone": phone,
                                "email": email,
                            },
                        )
                    except ValidationError:
                        st.warning("Check the synthetic name, date of birth, phone and email.")
    if (
        stage
        in {
            State.PROFILE_PENDING,
            State.QUOTATION_READY,
            State.PROPOSAL_DRAFT,
            State.PROPOSAL_INELIGIBLE,
        }
        and workflow["customer_id"]
    ):
        product = app.enquiry.product(workflow["product_id"], workflow["product_version"])
        with st.form("quote-request"):
            st.caption(f"{product.doc_id} · INR {product.coverage:,} · {product.term_years} years")
            frequency = st.selectbox(
                "Premium frequency", ["annual", "monthly"], key="quote_frequency"
            )
            riders = st.multiselect("Supported riders", product.riders)
            if st.form_submit_button("Calculate quote", key="quote_submit"):
                emit(
                    "quote",
                    {
                        "product_id": product.doc_id,
                        "product_version": product.version,
                        "coverage": product.coverage,
                        "term_years": product.term_years,
                        "frequency": frequency,
                        "riders": riders,
                    },
                )
    if stage in {
        State.QUOTATION_READY,
        State.PROPOSAL_DRAFT,
        State.PROPOSAL_INELIGIBLE,
    } and view.get("quote_id"):
        count = st.number_input("Number of nominees", 1, 5, 1, key="nominee_count")
        with st.form("proposal-details"):
            rows = []
            for index in range(count):
                name = st.text_input(f"Nominee {index + 1} synthetic name", key=f"nominee_{index}")
                share = st.number_input(
                    f"Nominee {index + 1} share (%)",
                    0.01,
                    100.0,
                    100.0 / count,
                    step=0.01,
                    key=f"share_{index}",
                )
                rows.append({"name": name, "share": str(round(share, 2))})
            confirm = st.checkbox("Confirm synthetic proposal declarations", key="declaration")
            review = st.checkbox("Flag this synthetic proposal for review", key="review")
            if st.form_submit_button("Save current proposal", key="proposal_submit"):
                from pydantic import ValidationError

                try:
                    emit(
                        "proposal",
                        {
                            "quote_id": view["quote_id"],
                            "nominees": rows,
                            "declarations_confirmed": confirm or None,
                            "requires_review": review,
                        },
                    )
                except ValidationError:
                    st.warning("Provide synthetic nominee names and positive shares.")
    if stage == State.PROPOSAL_DRAFT and st.button("Submit underwriting", key="underwrite_submit"):
        emit("submit")
    if stage in {State.PAYMENT_PENDING, State.PAYMENT_FAILED}:
        if view.get("payment_status") == "STARTED":
            if st.button("Recover reserved mock payment", key="recover_payment"):
                emit("recover_payment")
        else:
            mode = st.selectbox("Payment simulation", list(PaymentMode), key="payment_mode")
            label = (
                "Authorize mock retry"
                if stage == State.PAYMENT_FAILED
                else "Run authorized mock payment"
            )
            if st.button(label, key="payment_submit"):
                emit("payment", {"mode": mode, "retry": stage == State.PAYMENT_FAILED})
    if stage == State.PAYMENT_UNKNOWN and st.button(
        "Reconcile mock payment", key="reconcile_submit"
    ):
        emit("reconcile")
    if stage in {State.ISSUANCE_PENDING, State.ISSUANCE_RECOVERY_PENDING}:
        if st.button(
            "Issue synthetic policy" if stage == State.ISSUANCE_PENDING else "Retry issuance",
            key="issue_submit",
        ):
            emit("issue")
        if stage == State.ISSUANCE_RECOVERY_PENDING and st.button("Request simulated reversal"):
            emit("reverse")
    if policy := view.get("policy_id"):
        if st.button(
            "Generate certificate"
            if stage == State.CERTIFICATE_PENDING
            else "Regenerate certificate",
            key="certificate_submit",
        ):
            emit("certificate", policy_id=policy)
        if stage == State.ISSUED:
            details = app.issuance.service(token, thread, policy)
            st.write(f"{policy} · INR {details['coverage']:,} · {details['status']}")
            try:
                artifact = app.issuance.certificate(token, thread, policy)
                st.download_button(
                    "Download training certificate", artifact, policy + ".pdf", "application/pdf"
                )
            except BusinessError as error:
                st.caption(str(error))
            with st.form("service-wording"):
                question = st.text_input("Ask about issued policy wording")
                if st.form_submit_button("Ask about policy") and question:
                    emit("service", policy_id=policy, question=question)
    if stage in PREPAYMENT and st.button("Cancel current workflow", key="cancel_workflow"):
        emit("cancel")


def command_from_view_model(thread, view, event_id):
    from kavach.actions import CommandInput

    return CommandInput.model_validate(command_from_view(thread, view, event_id))


def show_summary(summary):
    quote = summary["quote"]
    st.write(
        f"{summary['product_id']} · INR {quote['request']['coverage']:,} · "
        f"{quote['request']['term_years']} years · INR {quote['installment']} "
        f"({quote['request']['frequency']})"
    )
    if summary["nominees"]:
        st.table(summary["nominees"])
    riders = ", ".join(quote["request"]["riders"]) or "None"
    st.caption(
        f"Riders · {riders} | Rates · {quote['rate_version']} | Rules · {quote['rule_version']}"
    )
    declaration = "Confirmed" if summary["declarations_confirmed"] else "Incomplete"
    st.caption(f"Declaration · {declaration}")
    st.caption(f"Quote expiry {quote['expires_at']} · Proposal expiry {summary['expires_at']}")


def main():
    st.set_page_config(page_title="KAVACH", page_icon="🛡", layout="centered")
    app = application(
        os.getenv("KAVACH_RUNTIME", "runtime"),
        os.getenv("KAVACH_PROVIDER_CONFIG"),
        os.getenv("KAVACH_PROVIDER_MODE", "offline") == "offline",
    )
    if "thread" not in st.session_state:
        st.session_state.thread, st.session_state.token = app.new_chat()
    thread, token = st.session_state.thread, st.session_state.token
    with st.sidebar:
        if st.button("New chat", key="new_chat"):
            st.session_state.thread, st.session_state.token = app.new_chat(token)
            st.rerun()
        for shortcut, label in (("profiles", "My profiles"), ("policies", "My policies")):
            if st.button(label, key=f"shortcut_{shortcut}"):
                send(
                    app,
                    {
                        "kind": shortcut,
                        "command": command_from_view(thread, {"workflow": None}, unique_id()),
                    },
                )
        threads = app.chat.threads(token)
        if len(threads) > 1:
            select = st.selectbox(
                "Chat history", threads, index=threads.index(thread), key="chat_history"
            )
            if st.button("Open conversation"):
                st.session_state.thread = select
                st.rerun()
        with st.expander("Resume"):
            st.caption("Save this synthetic resume credential to reopen your conversations.")
            st.code(token)
            secret = st.text_input("Resume credential", type="password", key="resume_secret")
            if st.button("Resume latest conversation"):
                known = app.chat.threads(secret)
                if known:
                    st.session_state.thread, st.session_state.token = known[0], secret
                    st.rerun()
                st.warning("No conversation found for that credential.")
    st.title("KAVACH")
    st.caption("Synthetic insurance training")
    view = app.controls(token, thread)
    if workflow := view.get("workflow"):
        st.caption("Progress · " + workflow["status"].replace("_", " ").title())
    history = app.chat.history(token, thread)
    with st.expander("Agent Execution Monitor"):
        entries = app.trace_history(token, thread)
        if entries:
            st.table(
                [
                    {
                        "Agent": entry.agent_id,
                        "Node": entry.node_id,
                        "Event": entry.event_type,
                        "Result": entry.status,
                    }
                    for entry in entries[-20:]
                ]
            )
        else:
            st.caption("Execution events appear here after a chat action.")
    for turn in history:
        with st.chat_message("user"):
            st.write(turn.label)
        with st.chat_message("assistant"):
            render(AgentResponse.model_validate(turn.response))
    with st.chat_message("assistant"):
        st.caption(DISCLAIMER)
        controls(app, view)
    if prompt := st.chat_input("Ask about a policy"):
        send(app, {"kind": "text", "event_id": unique_id(), "text": prompt})


if __name__ == "__main__":
    main()
