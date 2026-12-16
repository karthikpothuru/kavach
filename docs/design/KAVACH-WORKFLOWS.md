# KAVACH v3.0 workflows and transitions

| From | Explicit actor and action | Required condition and next state |
| --- | --- | --- |
| ENQUIRY | Customer selects product | Valid catalog revision, then PROFILE_PENDING |
| PROFILE_PENDING | Customer creates profile and requests quote | Valid owned profile and rate, then QUOTATION_READY |
| QUOTATION_READY | Customer submits proposal | Current owned quote and valid draft fields, then PROPOSAL_DRAFT |
| PROPOSAL_DRAFT | Customer submits underwriting | Complete current proposal, then UNDERWRITING_PENDING |
| UNDERWRITING_PENDING | Underwriting aggregates | Eligible → PROPOSAL_APPROVAL_PENDING, rejected → PROPOSAL_INELIGIBLE, missing → PROPOSAL_DRAFT, referral → REVIEW_PENDING |
| REVIEW_PENDING | Authorized synthetic reviewer acts | Current referral, then PROPOSAL_APPROVAL_PENDING or PROPOSAL_INELIGIBLE |
| PROPOSAL_APPROVAL_PENDING | Customer approves G01 | Valid current gate, then PROPOSAL_APPROVED |
| PROPOSAL_APPROVED | Workflow opens G02 | Current G01 evidence, then CONSENT_PENDING |
| CONSENT_PENDING | Customer accepts G02 | Current explicit declaration and consent, then PURCHASE_CONFIRMATION_PENDING |
| PURCHASE_CONFIRMATION_PENDING | Customer authorizes G03 | Current quote, proposal, approvals and eligibility, then PAYMENT_PENDING |
| PAYMENT_PENDING | Simulator executes | Unseen current authorized attempt, then PAYMENT_FAILED, PAYMENT_UNKNOWN or ISSUANCE_PENDING |
| PAYMENT_UNKNOWN | Purchase reconciles | Resolve saved outcome before retry, then PAYMENT_FAILED or ISSUANCE_PENDING |
| PAYMENT_FAILED | Customer authorizes a retry | Existing outcome known, quote current and attempt budget available, then PAYMENT_PENDING |
| ISSUANCE_PENDING | Issuance creates policy | Verified successful mock payment and all prerequisites, then CERTIFICATE_PENDING |
| ISSUANCE_PENDING | Issuance fails | Persist recovery state ISSUANCE_RECOVERY_PENDING |
| ISSUANCE_RECOVERY_PENDING | Issuance retries or reverses | Issue once or audit REVERSED only under approved irreversible simulation conditions before any policy exists |
| CERTIFICATE_PENDING | Issuance publishes or regenerates | Existing owned policy, then ISSUED after artifact verification |
| Unpaid states | Customer modifies/cancels or clock expires | Safe to change, then new version and renewed checks, CANCELLED, or EXPIRED |
| ISSUED | Customer requests servicing | Return authorized immutable record or original wording. Keep ISSUED. |

Any illegal actor, stale revision, forged or repeated event yields a deterministic rejection. Quote and proposal clocks are verified at pre-payment writes. Unknown outcomes reconcile before cancellation or expiry can close a financially ambiguous workflow. A material edit retains earlier revisions, invalidates earlier gate and underwriting results and generates a fresh quote when required. Recovery after restart reads the business DB and continues only the outstanding idempotent operation.

```mermaid
sequenceDiagram
    participant C as Customer
    participant G as StateGraph
    participant B as Business SQLite
    participant S as Simulator
    C->>G: Submit typed proposal
    G->>B: Persist version
    par Age and maturity
        G->>G: Check configured age band and maturity
    and Coverage and term
        G->>G: Verify selected product, rate and riders
    and Nominees and declaration
        G->>G: Check required information and allocations
    end
    G->>B: Persist fan-in decision
    loop Each of G01, G02, G03
        G-->>C: Durable interrupt
        C->>G: Bound explicit action
        G->>B: Store decision for that revision
    end
    G->>S: Simulate verified amount
    S-->>G: Result or unknown
    G->>B: Reconcile and confirm success
    G->>B: Issue policy once
    G-->>C: Certificate or recovery action
```

| Journey | Preconditions and steps | Alternate outcome and evidence |
| --- | --- | --- |
| D01 enquiry | Anonymous customer searches, compares, refines an exact/range condition | Contradictions clarify and no match retains constraints |
| D02 selection | Select verified product and enter synthetic profile | Invalid fields keep proposal unavailable |
| D03 quote and proposal | Supported exact catalog combination, valid nominees | Missing factor and expired quote fail safely |
| D04 underwriting | Submit immutable proposal and fan out | Missing, ineligible and referred decisions persist independently |
| D05 edit | Change proposal before payment | Existing decisions and controls become stale |
| D06 gates | Approve, consent, authorize. Ask a policy question while paused | Read-only answer leaves the interrupt intact |
| D07 payment | Attempt fails or response is unknown | Reconcile first and require a new authorized retry |
| D08 restart | Restart during pause or after payment commit | Restore pending gate or resume only issuance |
| D09 issue | Verify receipt, create one policy and publish certificate | Regenerate PDF and service owned policy without payment |
| D10 adversarial | Submit forged, stale, duplicate and foreign inputs | Block unsafe effects and show sanitized events |
