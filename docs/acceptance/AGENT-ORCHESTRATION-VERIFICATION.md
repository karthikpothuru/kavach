# Agent orchestration verification

Use the frozen `96253e2` application and [manual case IDs](MANUAL-TEST-CASES.csv). The monitor is scoped to the current conversation and shows the most recent 20 records with Agent, Node, Event and Result. Its rows use telemetry labels. For example, `human_gate` is a telemetry node label and `wait_for_human` is the actual LangGraph node.

## Trace the implementation

| Pattern | Implemented source and entry | Owner observation |
| --- | --- | --- |
| Supervisor routing | [`graph.py`](../../src/kavach/graph.py#L48) `supervisor`, [`routing.py`](../../src/kavach/routing.py#L118) `classify` and `authorize_recommendation`, [`controller.py`](../../src/kavach/controller.py#L189) `Controller._recommend` | MT-01/02 and MT-24. A normal search reaches `enquiry/retrieve`. An unsafe input ends with a supervisor guardrail rejection. Live recommendations are limited to permitted read-only routing. |
| Six logical agents | `Agent` and `AGENTS` in [`routing.py`](../../src/kavach/routing.py#L33), `Controller._perform` and `OPERATIONS` in [`controller.py`](../../src/kavach/controller.py#L256) | Follow MT-01 through issuance. See supervisor plus enquiry, proposal, underwriting, purchase and issuance. REVIEW decisions are routed through underwriting. |
| Sequential and conditional routing | `WorkflowGraphs._compile` in [`graph.py`](../../src/kavach/graph.py#L105) uses `START → supervisor → selected agent or clarify → END`. `specialist` compiles each `<agent>_operation` subgraph with an agent check. [`transitions.py`](../../src/kavach/transitions.py#L50) protects durable transitions. | Correlate the typed action's `route_selected`, `tool_start`, `tool_end` and `node_end`. Follow progress and transition events across successive user actions. A journey consists of multiple graph invocations. |
| Enquiry subgraph | `WorkflowGraphs.query` invokes the read-only enquiry graph. [`enquiry.py`](../../src/kavach/enquiry.py#L86) `Enquiry.answer` uses the inherited retriever and grounded response logic. | Ask the enquiry in MT-12 while G01 is displayed. See `enquiry/retrieve` and cited IDs, then the same approval gate. Ordinary read-only enquiry does not emit the same typed-action `route_selected` sequence. |
| Parallel fan-out and fan-in | [`underwriting.py`](../../src/kavach/underwriting.py#L145) `compile_risk_graph` sends `fan_out → age_results, product_results, declaration_results`. A join edge from all three feeds `fan_in`, which aggregates the decision. `Underwriting.submit` persists it. | MT-08 to MT-10. Filter one correlation ID. Expect three branch starts and completions and a single `rule_result` for `underwriting/submit`. End order is variable. The monitor does not show `fan_in` under that exact label. |
| Interrupts and resume | [`approvals.py`](../../src/kavach/approvals.py#L89) `ApprovalFlow` compiles `inspect_gate → wait_for_human → commit_decision → inspect_gate`. `_wait` calls `interrupt`. `resume` checks ownership, proposal version, revision, state, pending payload and action before invoking `Command(resume={interrupt_id: ...})`. | MT-12 to MT-14, MT-21/22. Observe messages for G01/G02/G03, `interrupt` and `resume` events and a decision for the active revision. |
| Checkpoint persistence | `WorkflowGraphs.__init__` opens `kavach_checkpoints.db` using `SqliteSaver`. The controller supplies the same saver to `ApprovalFlow`; its config identifies the thread. Normal controller dispatch uses the separately compiled, non-persisted dispatch graph. | MT-21. Stop and restart with the same runtime and restore the conversation using its private credential. Compare the pending gate and revision. |
| Retry and recovery | `ApprovalFlow.recover` consults the approval ledger. [`purchase.py`](../../src/kavach/purchase.py#L132) `Purchase._pay_attempt`, `recover`, `reconcile`; [`issuance.py`](../../src/kavach/issuance.py#L84) `Issuance.issue` and `publish`. Supervisor recommendation retries are bounded by `structured_retries`. | MT-16/17/21. Check an explicit retry after failure, reconciliation before retry on unknown, and resumed progress without a duplicate decision. |
| Idempotency | [`actions.py`](../../src/kavach/actions.py#L26) `BusinessActions.execute` scopes event IDs to thread and request digest. [`repository.py`](../../src/kavach/repository.py#L86) defines unique payment event IDs, one successful payment per workflow and one policy per workflow and payment. | MT-17/18/19. Check ledger deltas using the Windows guide's read-only query. The simulator's `DUPLICATE_REQUEST` delivers the same attempt twice internally. |
| Memory | [`memory.py`](../../src/kavach/memory.py#L27) `ChatRepository` owns chat turns and summaries in `kavach_memory.db`. `Controller._text` restores the saved enquiry summary if its provenance matches the source. `Enquiry.context` and `restore` retain typed search preferences. | MT-21/23. Restore an owned conversation and reference its first result. A separate browser owner cannot see the history, profiles or policies. |
| Context engineering | [`context.py`](../../src/kavach/context.py#L44) `assemble` applies agent budgets, source priority and trusted-text rules for the supervisor advisory request. [`orchestrator.py`](../../src/insurance_poc/orchestrator.py) and [`grounding.py`](../../src/insurance_poc/rag/grounding.py) handle validated query constraints and grounded enquiry. | MT-01/02/20/24. Compare returned citations and source IDs, and confirm an unsafe prompt stays out of the structured log. This is observable behavior, not a display of model reasoning. |

## Save evidence from a synthetic run

Open **Agent Execution Monitor** before each major action and capture relevant rows without showing the **Resume** panel or reviewer control. Use the log in the active runtime for full history, UTC timestamps, hashed correlation/thread/workflow IDs, attributes, and error codes. The file is `execution.jsonl`; console provider logs are separate.

```powershell
$trace = Join-Path $env:KAVACH_RUNTIME 'execution.jsonl'
$events = Get-Content -LiteralPath $trace | ForEach-Object { $_ | ConvertFrom-Json }
$submission = $events | Where-Object { $_.event_type -eq 'rule_result' } | Select-Object -Last 1
$events | Where-Object { $_.correlation_id -eq $submission.correlation_id } |
    Select-Object timestamp_utc,agent_id,node_id,event_type,status,duration_ms,attributes
$events | Where-Object {
    $_.event_type -in @('interrupt','resume','approval','payment','reconciliation','issuance','guardrail')
} | Select-Object timestamp_utc,correlation_id,agent_id,node_id,event_type,status,error_code,attributes
```

Use branch timestamps to assess overlap. The branches can finish in any order. Look for the aggregated outcome after all three. If wall-clock timestamp resolution is insufficient to establish overlap, record that limitation. The frozen regression includes the [barrier-based parallelism test](../../tests/kavach/test_underwriting.py). Keep active `duration_ms` distinct from `attributes.human_wait_ms`. Unavailable `provider_tokens` is null.

Match exact case ID, run timestamp and correlation ID. Record scope boundaries when the monitor has no row for an internal node. Never attach raw resume credentials, synthetic reviewer secrets, approval payloads, private customer rows or authorization headers.
