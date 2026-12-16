# KAVACH v3.0 design and requirements

## Business requirements

KAVACH is a synthetic insurance lifecycle training POC. A demo customer searches the catalog anonymously, selects a product, onboards with synthetic details, requests a quote, proposes coverage, and proceeds through underwriting and explicit customer decisions to a simulated receipt and training certificate. Read-only servicing retrieves owned policies and original versioned policy wording. India and INR are the only supported jurisdiction and currency. Real payments, KYC, medical underwriting, binding coverage, claims and insurer integration are out of scope.

AS-4 supplies KAVACH requirements. AS-3 and its frozen release are regression references. The approved workspace scenarios and local requirement IDs come from specifications 01–15. The release must provide observed regression, 270 distinct executed goldens, six-agent graph topology, durable restart and recovery, and the complete single conversation. Scope, source and file precedence follow the separately recorded owner decision.

## Functional and assurance contracts

| Area | Requirement |
| --- | --- |
| Baseline | Export verified Lab 1 source independently. Account for each path and retain original and kit integrity evidence. |
| Enquiry | Anonymous browsing. Preserve strict filters, search, comparison, resolved follow-ups and verified citations. Validate a versioned catalog identity before handoff. |
| Customer and quote | Validate synthetic identity and derive age from UTC. Persist owned records. Use only configured rates, exact Decimal arithmetic and stored quote expiration. |
| Proposal and underwriting | Keep immutable proposal revisions. Three independent rule branches aggregate mandatory rejection, missing information, referral and eligibility. A technical error cannot advance. |
| Approvals | Three separate explicit customer events, plus review only when referred. Gates are bound to thread, workflow, proposal revision, action, actor, event and interrupt. |
| Purchase and issue | Mock amount from the quote. At most three authorized attempts, reconcile unknown before retry, unique success and unique policy. Separate certificate recovery from policy issuance. |
| Servicing | Read-only owned lookup and grounded wording from the frozen product revision, with masked nominees and owned PDF access. |
| Orchestration | Typed agent and tool contracts, allowlisted routing and transitions, bounded retries, recursion and active processing timeout, durable checkpoints and independent read-only enquiry. |
| UI and memory | One Streamlit page with a durable transcript, inline components and approval cards, a read-only progress indicator, compact sidebar, optional structured monitor and CLI parity. Preserve scope and provenance through restart. |
| Assurance | Unit, integration, concurrency, security and actual UI evidence. Routing accuracy ≥95%, mandatory invariant assertions 100%, coverage ≥90%, Ruff clean. Distinguish offline, Windows Ollama and Ubuntu MaaS acceptance. |

## Architecture

```mermaid
flowchart LR
    UI[Streamlit chat] --> Controller
    CLI --> Controller
    Controller --> Supervisor[Supervisor StateGraph]
    Supervisor --> Enquiry[Enquiry subgraph]
    Supervisor --> Proposal[Proposal subgraph]
    Supervisor --> Underwriting[Underwriting subgraph]
    Supervisor --> Purchase[Purchase subgraph]
    Supervisor --> Issuance[Issuance subgraph]
    Proposal --> Onboarding[Reusable onboarding graph]
    Enquiry --> Lab1[Lab 1 retrieval and source validation]
    Proposal & Underwriting & Purchase & Issuance --> SQL[(Business SQLite)]
    Supervisor --> Checkpoints[(Checkpoint SQLite)]
    Controller --> Memory[(Memory SQLite)]
    Supervisor --> Audit[Sanitized execution events]
```

The controller resolves the owner before routing. Business state is authoritative and validates every write under a transaction. The graph carries references and typed validated results, with minimized customer data. Separate stores can commit independently. Retry uses the same event or operation identity, compares durable outcomes, and reconciles missing checkpoint work. The read-only graph accepts enquiry while customer gates are pending. Durable transcript replay renders view data and never resumes a gate.

| Agent | Input and allowed tools | Output and authority boundary |
| --- | --- | --- |
| Supervisor | Bounded scoped message or typed event and workflow references, structured route recommendation | Allowed intent and route or clarification. No business writes. |
| Enquiry | Scoped query, numeric filters, approved retrieval and owned servicing access | Verified citations, candidates and versioned selection. No approval or transaction authority. |
| Proposal | Typed synthetic profile, quote and proposal inputs, catalog and rate access | Owned profile, immutable quote, proposal version and explicit transition requests. Cannot set eligibility or payment status. |
| Underwriting | Immutable current proposal snapshot and versioned rule bundle | Independent rule results, persisted outcome and optional referral. Cannot edit a proposal or approve payment. |
| Purchase | Current eligibility and current validated gate refs, mock simulator and reconciliation | Audited attempts and durable mock receipt. Cannot issue a policy. |
| Issuance | Verified successful receipt and approved snapshot, certificate writer | One immutable policy and recoverable PDF. Cannot create a payment. |

## Data and implementation design

```mermaid
erDiagram
    SESSION ||--o{ THREAD : owns
    SESSION ||--o{ CUSTOMER : owns
    THREAD ||--o{ WORKFLOW : runs
    CUSTOMER ||--o{ QUOTE : requests
    PRODUCT ||--o{ QUOTE : identifies
    WORKFLOW ||--o{ PROPOSAL_VERSION : contains
    QUOTE ||--o{ PROPOSAL_VERSION : prices
    PROPOSAL_VERSION ||--o| UNDERWRITING : evaluates
    PROPOSAL_VERSION ||--o{ APPROVAL : records
    PROPOSAL_VERSION ||--o{ PAYMENT_ATTEMPT : authorizes
    PAYMENT_ATTEMPT ||--o| POLICY : funds
    POLICY ||--o| CERTIFICATE : renders
    WORKFLOW ||--o{ BUSINESS_EVENT : audits
```

Use parameterized SQL, foreign keys, unique constraints, WAL and expected revisions. Gate submission verifies the current stored result and interrupt binding before invoking resume. Business effects occur in separate idempotent nodes. All three approval actions are authorized separately. Payment attempts are sequenced per workflow and store an immutable amount, currency and idempotency key. A success must be unique within a workflow. Issuance requires the stored verified success and records the verified proposal and product revision. File generation is atomic where possible and can be repeated without creating any new policy.

Context construction follows agent contracts, authoritative current state, rules, scoped memory, source evidence and current input. Cap history before authoritative state. Send the provider only data screened for personal fields, instructions and secrets. Customer fields are accepted in typed local forms, stored with ownership and masked in outputs. Default to explicit offline fixture mode, with Windows Ollama and Ubuntu MaaS selected by operator configuration. Use TLS verification for MaaS and independent local paths.

## Supported pricing decisions

Use the manifest's explicit coverage and term for each product revision. The CSV has no purchasable ranges per product. It contains one 30-year and three 40-year pure-term selections that intersect the approved rate factors, and no 20-year pure-term selection. Keep the approved 20-year rate factor, reject unsupported catalog combinations, and keep every product searchable. The synthetic maturity cap is 85. A configured high coverage threshold of INR 20 million or an affirmative synthetic referral declaration triggers review. Entry age follows the approved 18–60 pricing bands. Only a configured rider applicable to the selected product can affect prices. Use INR paise with half-up rounding and derive monthly pricing from the unrounded annual amount. Display the rounded monthly amount, with no final installment adjustment in this simulator.

## Baseline adaptation

The CSV manifest is byte-fingerprinted and validated for unique doc IDs and UINs. Each CSV row yields one evidence document containing wording, with structured facts in metadata. PDF mode validates mapping and identity and builds evidence from page-aware sections. Section mode groups by numbered heading. Recursive mode handles one page at a time. The character splitter prefers natural separators and caps overlap at half the preceding span. An ID plus UIN prefix identifies the source, with chunk strategy and page and section metadata. The baseline builds an ephemeral Chroma or FAISS index and verifies counts and IDs, prefills strict metadata filters before ranking, groups chunks to return distinct policies and checks citations against evidence. KAVACH reuses this retrieval and grounding implementation while keeping Lab 1's mandatory onboarding and single-profile lock outside anonymous KAVACH enquiry.

## Architecture decisions

| ID | Decision |
| --- | --- |
| ADR-01 | Verify and preserve source and kit. KAVACH Git, storage, and runtime are local and independent. |
| ADR-02 | Compose a modular Python monolith and six logical agents through LangGraph. |
| ADR-03 | Catalog identity and deterministic rules provide business authority. LLM classifies and explains. |
| ADR-04 | Separate SQLite business, checkpoint and memory stores. Reconcile durable state using operation IDs. |
| ADR-05 | Use explicit HITL interrupts and approval event validation, with a separate read-only route. |
| ADR-06 | Simulate and reconcile payment locally. Create an immutable policy only after verified payment. |
| ADR-07 | Use ReportLab for the synthetic PDF with recoverable atomic publication. |
| ADR-08 | Use a single chat transcript, typed components and application services shared with CLI. |
| ADR-09 | Verify live provider results separately per platform. No remote release tag without evidence. |

## Threat model

Treat arbitrary user text, retrieved sources, LLM output, browser events and client paths as untrusted. Constrain intent, route, allowed tools and arguments; require event binding, expected revisions and ownership inside transactional operations. Validate source evidence and explicit strict filters. Protect contact fields from trace output and provider context. Use durable unique attempt, receipt and policy slots against concurrent replays. Derive artifact paths from verified server-side IDs and check owned access. Recover from timeouts and interrupted side effects by comparing authoritative receipts and policy records. The demo ownership token does not provide production authentication.
