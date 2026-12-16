# Project-owner acceptance checklist

**Frozen application** `96253e2`  
**Current disposition** Conditional release — pending live acceptance  
**Owner verdict** Pending

## Provenance and run details

- [ ] Record operator, date and time zone, platform, source commit or verified package hash, configured providers and model IDs.
- [ ] Use separate synthetic runtimes and mark each result as owner-executed. Keep the operator's engineering evidence separate.
- [ ] Record run IDs, timestamps, case IDs, expected versus observed results, exact errors and an evidence reference. Use Pass, Fail, Blocked or Not Run.
- [ ] Omit credentials, resume tokens, raw approval payloads, authorization headers and private or unnecessary customer data.

## Windows live walkthrough

- [ ] Follow the [Windows guide](WINDOWS-MANUAL-TEST-GUIDE.md) for activation, Ollama, model probes, index startup and safe shutdown.
- [ ] Execute the [manual case catalogue](MANUAL-TEST-CASES.csv) with the specified fixtures and branches. Record actual card text or observed behavior.
- [ ] Confirm the six agents and parallel rule branches using the [orchestration guide](AGENT-ORCHESTRATION-VERIFICATION.md). Record one correlation ID per representative action.
- [ ] Confirm exactly one successful mock payment and one policy for the happy path and replay run. Verify the downloaded PDF and owned servicing.
- [ ] Confirm a pending approval and the transcript survive a same-runtime process restart. Confirm session isolation, stale approval rejection and prompt-injection rejection.
- [ ] Start the live CLI separately. Compare the anonymous enquiry citations with the browser and exit safely.

## Ubuntu MaaS live gates

- [ ] Complete the [Ubuntu MaaS checklist](UBUNTU-MAAS-ACCEPTANCE-GUIDE.md) with the approved runtime.
- [ ] Verify package and locked dependency setup, TLS, structured chat output, embedding model and dimensions.
- [ ] Run the synthetic lifecycle using the live MaaS configuration. Retain sanitized evidence of citation, approvals, mock payment, issuance and certificate.
- [ ] Verify credential rotation and document sandbox reset or authorized persistence behavior. Report any remaining live gate as pending.

## Owner result record

| Scope | Result | Evidence reference | Notes |
| --- | --- | --- | --- |
| Windows live startup and CLI | Pending | | |
| Windows manual case set | Pending | | |
| Orchestration and observability | Pending | | |
| Ubuntu MaaS startup and workflow | Pending | | |
| Ubuntu credential rotation and recovery | Pending | | |
| Mandatory live gate disposition | Pending | | |

Return the completed checklist, deviations and sanitized evidence references. Keep the application frozen and reserve final tagging for a separate decision after every mandatory live acceptance gate passes.
