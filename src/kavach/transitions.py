"""Deterministic lifecycle edges shared by business services."""

from kavach.domain import BusinessError, State

EDGES = {
    State.ENQUIRY: {State.PROFILE_PENDING},
    State.PROFILE_PENDING: {State.QUOTATION_READY},
    State.QUOTATION_READY: {State.PROPOSAL_DRAFT},
    State.PROPOSAL_DRAFT: {State.UNDERWRITING_PENDING, State.QUOTATION_READY},
    State.UNDERWRITING_PENDING: {
        State.PROPOSAL_DRAFT,
        State.PROPOSAL_INELIGIBLE,
        State.REVIEW_PENDING,
        State.PROPOSAL_APPROVAL_PENDING,
    },
    State.REVIEW_PENDING: {
        State.PROPOSAL_APPROVAL_PENDING,
        State.PROPOSAL_INELIGIBLE,
        State.REVIEW_INFO_PENDING,
    },
    State.REVIEW_INFO_PENDING: {State.PROPOSAL_DRAFT},
    State.PROPOSAL_INELIGIBLE: {State.QUOTATION_READY, State.PROPOSAL_DRAFT},
    State.PROPOSAL_APPROVAL_PENDING: {State.PROPOSAL_APPROVED, State.PROPOSAL_DRAFT},
    State.PROPOSAL_APPROVED: {State.CONSENT_PENDING, State.PROPOSAL_DRAFT},
    State.CONSENT_PENDING: {State.PURCHASE_CONFIRMATION_PENDING, State.PROPOSAL_DRAFT},
    State.PURCHASE_CONFIRMATION_PENDING: {State.PAYMENT_PENDING, State.PROPOSAL_DRAFT},
    State.PAYMENT_PENDING: {State.PAYMENT_FAILED, State.PAYMENT_UNKNOWN, State.ISSUANCE_PENDING},
    State.PAYMENT_FAILED: {State.PAYMENT_PENDING, State.PROPOSAL_DRAFT},
    State.PAYMENT_UNKNOWN: {State.PAYMENT_FAILED, State.ISSUANCE_PENDING},
    State.ISSUANCE_PENDING: {State.ISSUANCE_RECOVERY_PENDING, State.CERTIFICATE_PENDING},
    State.ISSUANCE_RECOVERY_PENDING: {State.CERTIFICATE_PENDING, State.REVERSED},
    State.CERTIFICATE_PENDING: {State.ISSUED},
}

PREPAYMENT = frozenset(
    {
        State.ENQUIRY,
        State.PROFILE_PENDING,
        State.QUOTATION_READY,
        State.PROPOSAL_DRAFT,
        State.UNDERWRITING_PENDING,
        State.REVIEW_PENDING,
        State.REVIEW_INFO_PENDING,
        State.PROPOSAL_INELIGIBLE,
        State.PROPOSAL_APPROVAL_PENDING,
        State.PROPOSAL_APPROVED,
        State.CONSENT_PENDING,
        State.PURCHASE_CONFIRMATION_PENDING,
        State.PAYMENT_FAILED,
    }
)
for source in PREPAYMENT:
    EDGES[source].update({State.CANCELLED, State.EXPIRED})


def require_transition(source: State, target: State) -> None:
    if target not in EDGES.get(source, ()):
        raise BusinessError(
            "ILLEGAL_TRANSITION", "This action is unavailable in the current state."
        )
