"""Single-page native Streamlit chat for the synthetic lifecycle."""

import os
from decimal import Decimal
import sqlite3
from datetime import date
from pathlib import Path

from pydantic import ValidationError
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
from kavach.presentation import CATEGORY_NAMES, rider_label
from kavach.proposal import HEALTH_NOTICE, MISSING_RATE_MESSAGE, QUOTE_STATES, QuoteAvailability
from kavach.purchase import PaymentMode
from kavach.portal_design import portal_header
from kavach.repository import unique_id
from kavach.runtime_paths import runtime_path
from kavach.transitions import PREPAYMENT

TRAINING_NOTICE = (
    "KAVACH is a training and demonstration application. Policies, premiums and transactions "
    "are simulated. No actual insurance coverage is provided."
)


def review_poll_interval():
    try:
        interval = int(os.getenv("KAVACH_REVIEW_POLL_SECONDS", "5"))
    except ValueError:
        interval = 5
    return max(2, min(60, interval))


def review_panel(app, token, thread, view):
    status = app.review_status(token, thread)
    if not status:
        return
    state = status["status"]
    if state in {"pending", "applying"}:

        @st.fragment(run_every=review_poll_interval())
        def poll():
            try:
                updated = app.review_status(token, thread)
            except (sqlite3.Error, BusinessError):
                st.caption("Review status is temporarily unavailable. Retrying shortly.")
                return
            if updated != status:
                st.rerun(scope="app")
            if state == "pending":
                st.info("Your proposal is under review. We will update you here.")
            else:
                st.info("Review received; updating proposal.")

        poll()
    elif state == "approve":
        st.info("Review approved. Please confirm your proposal.")
    elif state in {"request_info", "reject"}:
        st.subheader(
            "Additional information requested"
            if state == "request_info"
            else "Underwriting declined this proposal"
        )
        if status["remarks"]:
            st.text(status["remarks"])
        if state == "request_info":
            with st.form(f"review-information-{status['review_id']}"):
                answer = st.text_area("Your response", max_chars=1000)
                if st.form_submit_button("Submit response for reassessment"):
                    try:
                        send(
                            app,
                            {
                                "kind": "review_information",
                                "command": command_from_view(thread, view, unique_id()),
                                "payload": {
                                    "review_id": status["review_id"],
                                    "version": status["version"],
                                    "round": status["round"],
                                    "response": answer,
                                },
                            },
                        )
                    except ValidationError:
                        st.warning(
                            "Enter the requested insurance information without private details."
                        )
        else:
            st.caption("You can revise the proposal or select another policy.")
    elif state == "conflict":
        st.warning(
            "The review could not be applied to the current proposal. Ask the reviewer to check its status."
        )


@st.cache_resource(show_spinner=False)
def application(root: str, config: str | None, offline: bool):
    settings = provider_settings(Path(config) if config else None)
    return Controller(Path(root), offline=offline, settings=settings)


def policy_offer_context(app, product, age):
    try:
        if age is None:
            return None, None
        metadata = app.quote_metadata(product, age)
    except BusinessError:
        return None, None
    wording = app.enquiry.policy_documents[product["doc_id"]].page_content
    return QuoteAvailability.model_validate(metadata["quote_availability"]), wording


def render(response: AgentResponse, *, selection=None, workflow=None, offer_context=None) -> None:
    component = response.component
    missing_rate = isinstance(component, ErrorCard) and component.code == "MISSING_RATE"
    legacy_registration = response.text == "Registered synthetic profile."
    st.markdown(
        MISSING_RATE_MESSAGE
        if missing_rate
        else "Customer profile registered successfully."
        if legacy_registration
        else response.text
    )
    if preview := response.recommendation_preview:
        render(
            response.model_copy(
                update={
                    "text": (
                        "Preliminary matches based on your profile. Ask for a specific insurance type to narrow the list."
                        if preview.products
                        else "No preliminary options match the available eligibility rules. Try a different insurance type or search."
                    ),
                    "component": preview,
                    "recommendation_preview": None,
                }
            ),
            selection=selection,
            workflow=workflow,
            offer_context=offer_context,
        )
        return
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
            for position, (row, product) in enumerate(
                zip(rows, component.products, strict=True), 1
            ):
                with st.container(border=True):
                    st.write(f"**{position}. {row['Policy']}** · {row['Insurer']}")
                    st.caption(
                        f"Catalogue term {row['Term']} years · INR {row['Coverage (INR)']:,} · UIN {row['UIN']}"
                    )
                    if component.kind == "RECOMMENDATIONS":
                        if premium := product["indicative_premium"]:
                            st.write(f"Indicative premium INR {premium} · {product['frequency']}")
                        for reason in product["reasons"]:
                            st.caption(reason)
                    availability, wording = (
                        offer_context(product) if offer_context else (None, None)
                    )
                    if availability:
                        st.caption(availability.status.value)
                        if availability.can_request and not product.get("available_for_purchase"):
                            st.caption("Illustrative quote only. Online purchase unavailable.")
                    if not availability or not availability.can_request:
                        with st.expander(f"View policy details · {row['Policy']}"):
                            st.markdown(
                                wording or "Consult the cited policy wording for this offer."
                            )
                        continue
                    if not selection or (
                        workflow
                        and workflow["product_id"] == row["Policy"]
                        and State(workflow["status"]) not in QUOTE_STATES
                        and State(workflow["status"]) in PREPAYMENT
                    ):
                        continue
                    replacement = (
                        workflow
                        and workflow["proposal_version"] > 0
                        and State(workflow["status"]) in PREPAYMENT
                        and workflow["product_id"] != row["Policy"]
                    )
                    confirmed = bool(replacement) and st.checkbox(
                        "Replace the current proposal",
                        key=(
                            f"replace-{response.message_id}-{row['Policy']}-"
                            f"{workflow['workflow_id']}-{workflow['revision']}"
                        ),
                        help="A replacement requires a new quote, underwriting and customer approvals.",
                    )
                    if st.button(
                        f"Get a quote · {row['Policy']}",
                        key=f"offer-{response.message_id}-{row['Policy']}",
                        disabled=bool(replacement and not confirmed),
                    ):
                        selection(product, component.result_version, confirmed)
    elif isinstance(component, ApprovalCard):
        gate = component.gate
        st.caption(f"Recorded control for {gate['gate']} · Proposal v{gate['proposal_version']}")
    elif isinstance(component, BusinessCard):
        d = component.details
        if component.kind == "QUOTATION_CARD":
            quote = d["quote"]
            st.write(
                f"INR {Decimal(quote['installment']):,.2f} · {quote['request']['frequency'].title()}"
            )
            st.caption(
                f"Illustrative quote · {quote['rate_version']} · Valid until {quote['expires_at']}"
            )
            if not quote.get("rating"):
                st.write(f"{quote['installment']} per {quote['request']['frequency']}")
            if rating := quote.get("rating"):
                st.caption("Training illustration. Simulated purchase available." if d.get("purchase_available")
                           else "Training illustration only. Online purchase unavailable.")
                if end := d.get("coverage_end"):
                    st.text(f"Simulated coverage ends {end}. Rating uses the {quote['request']['term_years']}-year catalogue term.")
                if not rating["health_cover"]:
                    st.caption(f"Simulated premium payment term: {rating['payment_years']} years")
                if rating["health_cover"]:
                    st.caption(HEALTH_NOTICE)
                    st.caption(f"Cover: {rating['health_cover'].title()}")
                rows = [
                    ("Annual base premium" if rating["strategy"] != "ulip" else "Annual life cover charge", rating["annual_base"]),
                    ("Annual rider cost", rating["annual_riders"]),
                ]
                if rating["strategy"] == "ulip":
                    rows.extend([
                        ("Gross annual contribution", rating["annual_contribution"]),
                        ("Simulated allocation charge", rating["annual_allocation_charge"]),
                        ("Simulated administration charge", rating["annual_administration"]),
                        ("Net illustrative amount allocated", rating["annual_net_investment"]),
                    ])
                rows.append(("Total illustrative annual premium", quote["annual"]))
                st.table([{"Component": name, "INR": amount} for name, amount in rows])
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
                    st.text(excerpt["text"])
                    st.caption(
                        f"{excerpt.get('doc_id', '')} · Page {excerpt.get('page_start') or 'CSV'}"
                    )
            for key, label in (("owned_profiles", "profiles"), ("owned_policies", "policies")):
                if key in d:
                    if d[key]:
                        st.table(d[key])
                    else:
                        st.caption(f"No saved {label} yet.")
    elif isinstance(component, ErrorCard):
        if missing_rate:
            st.caption(
                "Modify available quote details, change policy, search alternatives, or cancel the workflow."
            )
        else:
            st.caption("Check the request and use the available controls.")
    elif isinstance(component, FormCard) and response.human_input and not legacy_registration:
        st.caption("Complete the available form below.")
    for citation in response.citations:
        page = f" · p. {citation.page_start}" if citation.page_start else ""
        st.caption(f"{citation.doc_id} · {citation.uin} · {citation.insurer}{page}")


def send(app: Controller, raw: dict) -> None:
    reply = app.handle(st.session_state.token, st.session_state.thread, raw)
    if reply.thread_id != st.session_state.thread:
        st.session_state.thread = reply.thread_id
        st.session_state.pop("servicing_policy", None)
        st.session_state.pop("show_owned_policies", None)
    st.rerun()


def controls(app: Controller, view: dict) -> None:
    token, thread = st.session_state.token, st.session_state.thread
    workflow = view.get("workflow")
    stage = State(workflow["status"]) if workflow else None

    def emit(kind, payload=None, **extras):
        raw = {"kind": kind, "command": command_from_view(thread, view, unique_id()), **extras}
        if payload is not None:
            raw["payload"] = payload
        send(app, raw)

    if not view["registration"]:
        st.subheader("Enter customer profile to begin")
        options = {item["id"]: item["label"] for item in app.proposals.profiles(token, thread)}
        if options:
            with st.form("reuse-profile"):
                selection = st.selectbox(
                    "Saved customer profile", list(options), format_func=options.get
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
            phone = st.text_input("Phone", key="customer_phone")
            email = st.text_input("Email", key="customer_email")
            country = st.selectbox("Country", ["India"], key="customer_country")
            if st.form_submit_button("Save profile", key="profile_submit"):
                if born is None:
                    st.warning("Enter a date of birth.")
                else:
                    try:
                        emit(
                            "profile",
                            {
                                "first_name": first,
                                "last_name": last,
                                "dob": born.isoformat(),
                                "phone": phone,
                                "email": email,
                                "country": country,
                            },
                        )
                    except ValidationError:
                        st.warning("Check the name, date of birth, phone and email.")
        return

    if stage is None or stage in {State.CANCELLED, State.EXPIRED, State.REVERSED}:
        st.caption("Ask for a recommendation, search the catalogue, or enter a policy ID.")
        return

    if view.get("can_expire") and stage != State.QUOTATION_READY:
        st.warning("This proposal has expired.")
        if st.button("Close expired workflow", key="workflow_expire"):
            emit("expire")
        return
    if gate := view.get("gate"):
        heading = {
            "G01": "Review your proposal",
            "G02": "Confirm your consent",
            "G03": "Authorize simulated purchase",
            "REVIEW": "Underwriting review",
        }[gate["gate"]]
        st.subheader(heading)
        st.caption(f"Proposal version {gate['proposal_version']}")
        summary = app.proposals.summary(token, command_from_view_model(thread, view, unique_id()))
        show_summary(summary)
        if gate["gate"] == "G02":
            st.write(
                "I confirm the synthetic declaration and consent to continue this training workflow."
            )
        if gate["gate"] == "G03":
            st.write("I explicitly authorize the displayed simulated installment.")
        if gate["gate"] == "REVIEW":
            if st.button("Cancel current workflow", key="cancel_referral"):
                emit("cancel")
            return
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
        if options := view.get("quote_options"):
            defaults = view.get("quote_defaults", {})
            illustration = options.get("illustration")
            with st.form(f"quote-request-{workflow['workflow_id']}"):
                st.caption(
                    f"{product.doc_id} · {CATEGORY_NAMES[product.policy_type]} · "
                    f"INR {product.coverage:,} · Catalogue term {product.term_years} years"
                )
                frequency = st.selectbox(
                    "Premium frequency",
                    options["frequencies"],
                    index=(
                        options["frequencies"].index(defaults["frequency"])
                        if defaults.get("frequency") in options["frequencies"]
                        else 0
                    ),
                    key=f"quote-frequency-{workflow['workflow_id']}",
                )
                riders = st.multiselect(
                    "Supported riders",
                    options["riders"],
                    default=defaults.get("riders", []),
                    format_func=rider_label,
                    max_selections=4,
                )
                payload = {
                    "product_id": product.doc_id,
                    "product_version": product.version,
                    "coverage": product.coverage,
                    "term_years": product.term_years,
                    "frequency": frequency,
                    "riders": riders,
                }
                if illustration:
                    if product.policy_type != "health_indemnity":
                        st.caption(f"Simulated premium payment term: {illustration['payment_years']} years.")
                    if view.get("category_purchase") == "health_indemnity":
                        st.caption(HEALTH_NOTICE)
                        st.caption("Simulated purchase is available for individual cover only.")
                    elif not view.get("category_purchase"):
                        st.caption("Quotation only. Online purchase unavailable.")
                    typed = {"payment_years": illustration["payment_years"]}
                    if cover_options := illustration["health_cover"]:
                        typed["health_cover"] = st.selectbox(
                            "Health cover", cover_options, index=None, format_func=str.title,
                        )
                    if illustration["minimum_contribution"] is not None:
                        typed["annual_contribution"] = st.number_input(
                            "Annual contribution (INR)",
                            min_value=float(illustration["minimum_contribution"]),
                            max_value=float(illustration["maximum_contribution"]),
                            value=None,
                        )
                    payload["illustration"] = typed
                label = "Calculate illustrative quote" if illustration else "Calculate quote"
                if st.form_submit_button(label, key="quote_submit"):
                    emit(
                        "quote",
                        payload,
                    )
        else:
            st.info("This policy is available for enquiry only. " + MISSING_RATE_MESSAGE)
            st.caption(
                "Change the policy, search for alternatives in chat, or cancel this workflow."
            )
            alternatives = {offer["doc_id"]: offer for offer in view.get("quote_alternatives", [])}
            if alternatives:
                with st.expander("Search alternative policies"):
                    st.caption("These quotable offers may differ from your saved preferences.")
                    other = st.selectbox(
                        "Quotable policy",
                        sorted(alternatives),
                        index=None,
                        format_func=lambda key: (
                            f"{key} · {alternatives[key]['term_years']} years · "
                            f"INR {alternatives[key]['coverage']:,}"
                        ),
                        key=f"quote-alternative-{workflow['workflow_id']}",
                    )
                    replacing = bool(other and workflow["proposal_version"] > 0)
                    confirmed = replacing and st.checkbox(
                        "Replace the current proposal",
                        key=(
                            f"replace-alternative-{other}-{workflow['workflow_id']}-"
                            f"{workflow['revision']}"
                        ),
                        help="A replacement requires a new quote, underwriting and customer approvals.",
                    )
                    if st.button(
                        "Change selected policy",
                        disabled=other is None or (replacing and not confirmed),
                    ):
                        emit(
                            "select",
                            {
                                "product_id": other,
                                "product_version": alternatives[other]["version"],
                                "replace_confirmed": confirmed,
                            },
                        )
    if (
        stage
        in {
            State.QUOTATION_READY,
            State.PROPOSAL_DRAFT,
            State.PROPOSAL_INELIGIBLE,
        }
        and view.get("quote_id")
        and view.get("can_purchase")
    ):
        category = view.get("category_purchase")
        key_scope = f"-{workflow['workflow_id']}" if category else ""
        count = (0 if category in {"health_indemnity", "critical_illness"}
                 else st.number_input("Number of nominees", 1, 5, 1, key=f"nominee_count{key_scope}"))
        with st.form(f"proposal-details{key_scope}"):
            if category:
                if category == "health_indemnity":
                    st.info(HEALTH_NOTICE)
                st.text(CATEGORY_NAMES[category])
                if count == 0:
                    st.caption("The registered customer is the insured person.")
            rows = []
            for index in range(count):
                name = st.text_input(f"Nominee {index + 1} name", key=f"nominee_{index}{key_scope}")
                relationship = st.text_input(
                    f"Nominee {index + 1} relationship", key=f"relationship_{index}{key_scope}"
                )
                share = st.number_input(
                    f"Nominee {index + 1} share (%)",
                    0.01,
                    100.0,
                    100.0 / count,
                    step=0.01,
                    key=f"share_{index}{key_scope}",
                )
                rows.append(
                    {
                        "name": name,
                        "share": str(round(share, 2)),
                        "relationship": relationship.strip() or None,
                    }
                )
            if category:
                accuracy = st.radio("Is the information in this synthetic application accurate?", ("Yes", "No"),
                                    index=None, key=f"accuracy{key_scope}")
                review_choice = st.radio("Request reviewer assessment?", ("Yes", "No"), index=None,
                                         key=f"review{key_scope}")
                confirm = None if accuracy is None else accuracy == "Yes"
                review = None if review_choice is None else review_choice == "Yes"
            else:
                confirm = st.checkbox("Confirm proposal declarations", key="declaration") or None
                review = st.checkbox("Flag this proposal for review", key="review")
            if st.form_submit_button("Save current proposal", key="proposal_submit"):
                try:
                    emit(
                        "proposal",
                        {
                            "quote_id": view["quote_id"],
                            "nominees": rows,
                            "declarations_confirmed": confirm,
                            "requires_review": review,
                            **({"detail": {"category": category, **({"cover": "individual"}
                                if category == "health_indemnity" else {})}} if category else {}),
                        },
                    )
                except ValidationError:
                    st.warning("Provide nominee names and positive shares.")
    if stage == State.PROPOSAL_DRAFT and view.get("can_purchase") and st.button("Submit underwriting", key="underwrite_submit"):
        emit("submit")
    if stage in {State.PAYMENT_PENDING, State.PAYMENT_FAILED}:
        st.caption("No real money will be collected.")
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
            st.success("Policy successfully issued")
            if st.button("Explore another policy", key="explore_policy"):
                emit("explore_policy")
            with st.container(border=True):
                st.text(policy)
                if details.get("validity"):
                    st.info(details["validity"])
                    st.caption("Expired" if details["expired"] else "In force")
                st.text(
                    f"{details['product']['doc_id']} · Catalogue term {details['product']['term_years']} years · INR {details['coverage']:,}"
                )
                st.caption(f"Issued {details['issued']} · Coverage ends {details['end']}")
            try:
                artifact = app.issuance.certificate(token, thread, policy)
                st.download_button(
                    "Download training certificate", artifact, policy + ".pdf", "application/pdf"
                )
            except BusinessError as error:
                st.caption(str(error))
            st.caption("Use the conversation below to ask about your issued policy.")
    if stage in PREPAYMENT and st.button("Cancel current workflow", key="cancel_workflow"):
        emit("cancel")


def command_from_view_model(thread, view, event_id):
    from kavach.actions import CommandInput

    return CommandInput.model_validate(command_from_view(thread, view, event_id))


def show_summary(summary):
    quote = summary["quote"]
    if quote.get("validity_years"):
        st.info(HEALTH_NOTICE)
    st.write(
        f"{summary['product_id']} · INR {quote['request']['coverage']:,} · "
        f"Catalogue term {quote['request']['term_years']} years · INR {quote['installment']} "
        f"({quote['request']['frequency']})"
    )
    if summary["nominees"]:
        st.table(summary["nominees"], alt="Masked nominees and allocation shares.")
    riders = ", ".join(quote["request"]["riders"]) or "None"
    st.caption(
        f"Riders · {riders} | Rates · {quote['rate_version']} | Rules · {quote['rule_version']}"
    )
    declaration = "Confirmed" if summary["declarations_confirmed"] else "Incomplete"
    st.caption(f"Declaration · {declaration}")
    st.caption(f"Quote expiry {quote['expires_at']} · Proposal expiry {summary['expires_at']}")


def edit_profile(app, token, thread, view):
    with st.expander("Edit customer profile", on_change="rerun") as editor:
        if not editor.open:
            return
        current = app.profile_details(token, thread)
        registration = view["registration"]
        with st.form(f"profile-edit-{thread}-{registration['revision']}"):
            first = st.text_input("First name", current.first_name)
            last = st.text_input("Last name", current.last_name)
            dob = st.date_input(
                "Date of birth", current.dob, min_value=date(1906, 1, 1), max_value=date.today()
            )
            phone = st.text_input("Phone", current.phone)
            email = st.text_input("Email", current.email)
            country = st.selectbox("Country", [current.country])
            if st.form_submit_button("Save changes"):
                try:
                    send(
                        app,
                        {
                            "kind": "profile_edit",
                            "command": command_from_view(thread, view, unique_id()),
                            "payload": {
                                "customer_id": registration["id"],
                                "expected_revision": registration["revision"],
                                "profile": {
                                    "first_name": first,
                                    "last_name": last,
                                    "dob": dob,
                                    "phone": phone,
                                    "email": email,
                                    "country": country,
                                },
                            },
                        },
                    )
                except ValidationError:
                    st.warning("Check the name, date of birth, phone and email.")


def owned_policies_panel(app, token, thread):
    st.subheader("My policies")
    if st.button("Close My policies"):
        st.session_state.pop("show_owned_policies", None)
        st.rerun()
    rows = {row["id"]: row for row in app.issuance.policies(token, thread)}
    if not rows:
        st.info("No issued policies are available.")
        return
    policy = st.radio(
        "Issued policy",
        list(rows),
        index=None,
        key=f"owned-policy-{thread}",
        format_func=lambda row: f"{rows[row]['product_id']} · {rows[row]['issued']} · {row}",
    )
    if policy is None:
        return
    if st.button("Ask about this policy"):
        st.session_state.servicing_policy = (thread, policy)
        st.session_state.pop("show_owned_policies", None)
        st.rerun()
    try:
        artifact = app.issuance.certificate(token, thread, policy)
        st.download_button(
            "Download selected policy certificate",
            artifact,
            policy + ".pdf",
            "application/pdf",
            key=f"owned-certificate-{policy}",
        )
    except BusinessError as error:
        st.caption(str(error))


def main():
    st.set_page_config(page_title="KAVACH", page_icon="🛡", layout="centered")
    app = application(
        str(runtime_path()),
        os.getenv("KAVACH_PROVIDER_CONFIG"),
        os.getenv("KAVACH_PROVIDER_MODE", "offline") == "offline",
    )
    if "thread" not in st.session_state:
        st.session_state.thread, st.session_state.token = app.new_chat()
    thread, token = st.session_state.thread, st.session_state.token
    view = app.controls(token, thread)
    with st.sidebar:
        if st.button("New chat", key="new_chat"):
            st.session_state.thread, st.session_state.token = app.new_chat(token)
            st.rerun()
        if st.button("My profiles", key="shortcut_profiles"):
            send(
                app,
                {
                    "kind": "profiles",
                    "command": command_from_view(thread, {"workflow": None}, unique_id()),
                },
            )
        if st.button("My policies", key="shortcut_policies"):
            st.session_state.show_owned_policies = True
            send(
                app,
                {
                    "kind": "policies",
                    "command": command_from_view(thread, {"workflow": None}, unique_id()),
                },
            )
        if view["registration"]:
            edit_profile(app, token, thread, view)
        threads = app.chat.threads(token)
        if len(threads) > 1:
            select = st.selectbox(
                "Chat history",
                threads,
                index=threads.index(thread),
                key="chat_history",
                format_func=lambda value: f"Conversation {threads.index(value) + 1}",
            )
            if st.button("Open conversation"):
                st.session_state.thread = select
                st.rerun()
        with st.expander("Resume"):
            st.caption("Save this synthetic resume credential to reopen your conversations.")
            if st.checkbox("Show my resume credential", key="show_resume_credential"):
                st.code(token)
            with st.form("resume-owner", clear_on_submit=True):
                secret = st.text_input("Resume credential", type="password", key="resume_secret")
                if st.form_submit_button("Resume latest conversation"):
                    known = app.chat.threads(secret)
                    if known:
                        st.session_state.thread, st.session_state.token = known[0], secret
                        st.rerun()
                    st.warning("No conversation found for that credential.")
    portal_header("KAVACH")
    st.caption("Insurance Portal")
    if st.session_state.get("show_owned_policies"):
        owned_policies_panel(app, token, thread)
    servicing = st.session_state.get("servicing_policy")
    selected_policy = servicing[1] if servicing and servicing[0] == thread else None
    if selected_policy:
        st.caption(f"Policy selected for chat · {selected_policy}")
        if st.button("Clear policy selection"):
            st.session_state.pop("servicing_policy", None)
            st.rerun()
    if workflow := view.get("workflow"):
        st.caption("Progress · " + workflow["status"].replace("_", " ").title())
    history = app.chat.history(token, thread)
    with st.expander("Agent Execution Monitor", on_change="rerun") as monitor:
        entries = app.trace_history(token, thread) if monitor.open else []
        if monitor.open:
            st.caption("External tracing · " + app.trace.telemetry.health()["state"])
        if entries:
            st.table(
                [
                    {
                        "Agent": entry.agent_id,
                        "Node": entry.node_id,
                        "Event": entry.event_type,
                        "Result": entry.status,
                        "Code": entry.error_code or "",
                    }
                    for entry in entries[-20:]
                ]
            )
        else:
            st.caption("Execution events appear here after a chat action.")
    recommendations = app.recommender.latest(token, thread) if view["registration"] else None
    recent_product_turn = next(
        (
            turn.event_id
            for turn in reversed(history)
            if turn.response.get("recommendation_preview")
            or turn.response["component"]["kind"] in {"POLICY_CARDS", "RECOMMENDATIONS"}
        ),
        None,
    )
    mutable = not workflow or State(workflow["status"]) in PREPAYMENT | {
        State.CANCELLED,
        State.EXPIRED,
        State.REVERSED,
    }

    age = (
        app.profile_details(token, thread).age_on(app.actions.clock().date())
        if view["registration"]
        else None
    )

    def select_product(product, result_version, confirmed):
        send(
            app,
            {
                "kind": "select",
                "command": command_from_view(thread, view, unique_id()),
                "payload": {
                    "product_id": product["doc_id"],
                    "product_version": product["version"],
                    "result_version": result_version,
                    "replace_confirmed": confirmed,
                    "request_quote": True,
                },
            },
        )

    for turn in history:
        with st.chat_message("user"):
            st.text(
                "Submitted customer profile"
                if turn.label == "Registered synthetic profile"
                else turn.label
            )
        with st.chat_message("assistant"):
            response = AgentResponse.model_validate(turn.response)
            active = turn.event_id == recent_product_turn and (
                response.recommendation_preview is not None
                or (
                    isinstance(response.component, ProductCard)
                    and (
                        response.component.kind == "POLICY_CARDS"
                        or (
                            recommendations
                            and response.component.result_version == recommendations.version
                        )
                    )
                )
            )
            render(
                response,
                selection=select_product
                if active and mutable and age is not None and not selected_policy
                else None,
                workflow=workflow,
                offer_context=lambda product: policy_offer_context(app, product, age),
            )
    with st.chat_message("assistant"):
        if selected_policy:
            st.caption(
                "Read-only servicing. Clear the policy selection to return to the journey controls."
            )
        else:
            review_panel(app, token, thread, view)
            controls(app, view)
    st.caption(TRAINING_NOTICE)
    if prompt := st.chat_input(
        "Ask about a policy", disabled=not view["registration"], key="customer-chat-input"
    ):
        send(
            app,
            {
                "kind": "text",
                "event_id": unique_id(),
                "text": prompt,
                "selected_policy": selected_policy,
            },
        )


if __name__ == "__main__":
    main()
