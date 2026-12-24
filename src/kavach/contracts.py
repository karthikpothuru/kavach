"""Chat protocol for the Streamlit and CLI clients."""

from typing import Annotated, Literal

from pydantic import Field, JsonValue, TypeAdapter

from kavach.actions import CommandInput
from kavach.approvals import GateEvent
from kavach.domain import CategoryProposalInput, IllustrativeQuoteInput, Contract, CustomerInput, Identifier, ProposalInput, QuoteInput
from kavach.enquiry import Citation
from kavach.proposal import ProfileEdit, ProfileLink, Selection
from kavach.purchase import PayInput
from kavach.routing import Agent, TextRequest
from kavach.review_information import Information


class TextCard(Contract):
    kind: Literal["TEXT"] = "TEXT"


class ProductCard(Contract):
    kind: Literal["POLICY_CARDS", "COMPARISON_TABLE", "RECOMMENDATIONS"]
    products: list[dict[str, JsonValue]]
    result_version: int | None = None


class FormCard(Contract):
    kind: Literal["CUSTOMER_FORM", "NOMINEE_FORM"]
    workflow: dict[str, JsonValue]


class BusinessCard(Contract):
    kind: Literal[
        "QUOTATION_CARD",
        "PROPOSAL_SUMMARY",
        "UNDERWRITING_RESULT",
        "PAYMENT_CARD",
        "POLICY_CERTIFICATE",
        "EXECUTION_STATUS",
        "NEEDS_ASSESSMENT",
    ]
    details: dict[str, JsonValue]


class ApprovalCard(Contract):
    kind: Literal["APPROVAL_CARD", "CONSENT_CARD"]
    gate: dict[str, JsonValue]


class ErrorCard(Contract):
    kind: Literal["ERROR_CARD"] = "ERROR_CARD"
    code: Identifier


class AllowedAction(Contract):
    action: Identifier
    proposal_version: int = Field(ge=1)


Component = Annotated[
    TextCard | ProductCard | FormCard | BusinessCard | ApprovalCard | ErrorCard,
    Field(discriminator="kind"),
]


class AgentResponse(Contract):
    message_id: Identifier
    agent_id: Agent
    thread_id: Identifier
    workflow_id: Identifier | None = None
    text: str
    component: Component = TextCard()
    citations: list[Citation] = Field(default_factory=list)
    recommendation_preview: ProductCard | None = None
    human_input: bool = False
    allowed_actions: tuple[AllowedAction, ...] = ()


class SelectionEvent(Contract):
    kind: Literal["select"] = "select"
    command: CommandInput
    payload: Selection


class ProfileEvent(Contract):
    kind: Literal["profile"] = "profile"
    command: CommandInput
    payload: CustomerInput | ProfileLink


class ProfileEditEvent(Contract):
    kind: Literal["profile_edit"] = "profile_edit"
    command: CommandInput
    payload: ProfileEdit


class QuoteEvent(Contract):
    kind: Literal["quote"] = "quote"
    command: CommandInput
    payload: IllustrativeQuoteInput | QuoteInput


class ProposalEvent(Contract):
    kind: Literal["proposal"] = "proposal"
    command: CommandInput
    payload: CategoryProposalInput | ProposalInput


class ApprovalEvent(Contract):
    kind: Literal["approval"] = "approval"
    payload: GateEvent


class ReviewInformationEvent(Contract):
    kind: Literal["review_information"] = "review_information"
    command: CommandInput
    payload: Information


class PaymentEvent(Contract):
    kind: Literal["payment"] = "payment"
    command: CommandInput
    payload: PayInput


class WorkflowEvent(Contract):
    kind: Literal["cancel", "expire", "submit", "reconcile", "recover_payment", "issue", "reverse"]
    command: CommandInput


class CertificateEvent(Contract):
    kind: Literal["certificate"] = "certificate"
    command: CommandInput
    policy_id: Identifier


class ServicingEvent(Contract):
    kind: Literal["service"] = "service"
    command: CommandInput
    policy_id: Identifier
    question: str | None = Field(None, max_length=500, repr=False)


class ShortcutEvent(Contract):
    kind: Literal["profiles", "policies", "explore_policy"]
    command: CommandInput


UserEvent = Annotated[
    TextRequest
    | SelectionEvent
    | ProfileEvent
    | ProfileEditEvent
    | QuoteEvent
    | ProposalEvent
    | ApprovalEvent
    | ReviewInformationEvent
    | PaymentEvent
    | WorkflowEvent
    | CertificateEvent
    | ServicingEvent
    | ShortcutEvent,
    Field(discriminator="kind"),
]
USER_EVENT = TypeAdapter(UserEvent)
