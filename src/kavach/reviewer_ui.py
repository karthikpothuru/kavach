"""Separate Streamlit entry point for underwriting review."""

from datetime import UTC, datetime
import sqlite3

from pydantic import ValidationError
import streamlit as st

from kavach.domain import BusinessError
from kavach.proposal import HEALTH_NOTICE
from kavach.presentation import CATEGORY_NAMES
from kavach.portal_design import portal_header
from kavach.repository import unique_id
from kavach.reviewer import REASONS, ReviewerService
from kavach.runtime_paths import runtime_path


@st.cache_resource(show_spinner=False)
def reviewer_application(runtime):
    return ReviewerService(runtime)


def decision_controls(service, session, detail):
    if detail["status"] == "applying":
        st.info("Review received. Updating the proposal.")
        if st.button("Retry synchronization", key=f"retry-{detail['id']}"):
            result = service.retry(session, detail["id"])
            st.session_state.review_feedback = result["status"]
            st.rerun()
        return
    if detail["status"] != "pending" or detail["outcome"] != "REFER_FOR_REVIEW":
        return
    review_id = detail["id"]
    attempt = st.session_state.setdefault("review_attempt", {})
    event_id = attempt.setdefault(review_id, unique_id())
    actions = {
        "approve": "Approve",
        "reject": "Reject",
        "request_info": "Request additional information",
    }
    with st.form(f"review-decision-{review_id}"):
        action = st.radio("Decision", list(actions), index=None, format_func=actions.get)
        remarks = st.text_area(
            "Remarks (required for rejection or an information request)", max_chars=1000
        )
        confirmed = st.checkbox(
            f"Confirm this decision for proposal version {detail['version']}, round {detail['round']}"
        )
        if st.form_submit_button("Submit reviewer decision"):
            if not confirmed or not action:
                st.warning("Choose and confirm a decision for this proposal.")
                return
            try:
                result = service.submit(
                    session,
                    {
                        "review_id": review_id,
                        "version": detail["version"],
                        "round": detail["round"],
                        "event_id": event_id,
                        "action": action,
                        "remarks": remarks,
                    },
                )
                st.session_state.review_feedback = result["status"]
                st.rerun()
            except ValidationError:
                st.warning("Use plain text and enter a reason or question where required.")
            except BusinessError as error:
                st.warning(str(error))


def main():
    st.set_page_config(page_title="KAVACH — Underwriting Review", layout="wide")
    portal_header("KAVACH — Underwriting Review")
    try:
        service = reviewer_application(runtime_path())
    except (BusinessError, sqlite3.Error):
        st.error("The review store is unavailable. Check the AS-7 runtime and try again.")
        return
    session = st.session_state.get("reviewer_session")
    try:
        service.auth.require(session)
    except BusinessError:
        st.session_state.pop("reviewer_session", None)
        with st.form("reviewer-login", clear_on_submit=True):
            supplied = st.text_input("Reviewer credential", type="password")
            if st.form_submit_button("Sign in"):
                try:
                    st.session_state.reviewer_session = service.auth.login(supplied)
                    st.rerun()
                except BusinessError as error:
                    st.error(str(error))
        return
    if st.button("Sign out"):
        service.auth.logout(session)
        st.session_state.pop("reviewer_session", None)
        st.session_state.pop("review-selection", None)
        st.session_state.pop("review_attempt", None)
        st.session_state.pop("review_feedback", None)
        st.rerun()
    if result := st.session_state.pop("review_feedback", None):
        st.info(f"Reviewer decision status: {result.replace('_', ' ')}")
    try:
        totals = service.summary(session)
    except (BusinessError, sqlite3.Error):
        st.warning("Review totals are unavailable. Refresh the queue or sign in again.")
        return
    with st.container(horizontal=True):
        st.metric("Pending", totals["pending"])
        st.metric("Approved", totals["approve"])
        st.metric("Rejected", totals["reject"])
        st.metric("Information requested", totals["request_info"])
    st.caption("Pending counts actionable requests. Other totals count completed decision rounds.")
    view = st.radio("Review view", ["Pending proposals", "Review history"], horizontal=True)
    search = st.text_input("Search by proposal, customer reference, or policy ID", max_chars=100)
    reason = st.selectbox("Referral reason", REASONS, index=None)
    since = st.date_input("Submitted on or after", value=None)
    st.button("Refresh queue")
    page = st.number_input("Page", min_value=1, max_value=1001, value=1, step=1)
    try:
        result = service.queue(
            session,
            history=view == "Review history",
            search=search,
            reason=reason,
            since=since,
            page=page - 1,
        )
        st.caption(
            f"{result['total']} in {view.lower()} · oldest first · refreshed {datetime.now(UTC):%H:%M:%S} UTC"
        )
        items = {row["id"]: row for row in result["items"]}
        if not items:
            st.info("No reviews match the current view.")
            return
        st.table(
            [
                {
                    "Policy": row["policy"],
                    "Customer reference": row["customer"],
                    "Coverage": f"INR {row['coverage']:,}",
                    "Referral reason": row["reason"],
                    "Submitted": row["submitted"],
                    "Status": {
                        "approve": "Approved",
                        "reject": "Rejected",
                        "request_info": "Information requested",
                        "applying": "Synchronizing",
                    }.get(row["status"], row["status"].title()),
                }
                for row in items.values()
            ]
        )
        if len(items) == 1 and not st.session_state.get("review-selection"):
            only = next(iter(items.values()))
            st.button(
                f"Open {only['policy']}",
                on_click=st.session_state.update,
                args=({"review-selection": only["id"]},),
            )
        selected = st.selectbox(
            "Open proposal",
            list(items),
            index=None,
            key="review-selection",
            format_func=lambda key: f"{items[key]['policy']} · {items[key]['proposal']} · round {items[key]['round']}",
        )
        if selected:
            detail = service.detail(session, selected)
            st.subheader(
                f"{detail['policy']} · Proposal version {detail['version']}, round {detail['round']}"
            )
            if rating := detail.get("rating"):
                if rating["health_cover"]:
                    st.text(HEALTH_NOTICE)
                else:
                    st.text(f"{CATEGORY_NAMES[detail['category']]} · Premium payment term {rating['payment_years']} years")
                if detail["coverage_end"]:
                    st.text(f"Simulated coverage ends {detail['coverage_end']}. The catalogue term is used for rating.")
                if rating["health_cover"]:
                    st.text("Individual insured profile")
                if rating["annual_contribution"] is not None:
                    st.text(f"Annual contribution INR {rating['annual_contribution']} · Net illustrative allocation INR {rating['annual_net_investment']}")
            st.write(f"{detail['insurer']} · INR {detail['coverage']:,} · Catalogue term {detail['term']} years")
            st.write(
                f"Age {detail['age']} · INR {detail['premium']} {detail['frequency']} · {detail['nominees']} nominee(s)"
            )
            st.caption(
                f"Riders {', '.join(detail['riders']) or 'none'} · Rules {detail['rules_version']}"
            )
            st.subheader("Eligibility and referral rules")
            st.table(detail["rules"])
            if detail["principal"]:
                st.caption(f"{detail['status']} · {detail['principal']} · {detail['decided_at']}")
            if detail["remarks"]:
                st.text(detail["remarks"])
            for previous in detail["previous"]:
                st.text(
                    f"Round {previous['round']} · {previous['remarks']}\nResponse: {previous['response'] or 'Awaited'}"
                )
            decision_controls(service, session, detail)
    except (BusinessError, sqlite3.Error):
        st.warning("Review details are unavailable. Refresh the queue or sign in again.")
    st.caption("KAVACH is a training and demonstration application. Transactions are simulated.")


if __name__ == "__main__":
    main()
