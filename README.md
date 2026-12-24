# KAVACH v3.5.1

KAVACH is a synthetic insurance lifecycle training POC. Its six logical agents support anonymous enquiry, quotes and proposal revisions, parallel underwriting, explicit human approval, simulated payment, synthetic policy issuance, and read-only servicing. The demo uses invented customer data and does not provide insurance coverage or process real money.

**Status:** Conditional training POC. Windows Ollama was verified locally. Ubuntu MaaS live acceptance is pending. This public snapshot has a generic MaaS endpoint placeholder. Configure an approved gateway and inject credentials through the documented mechanism.

## Current release

This source tree follows the v3.5.1 Ubuntu deployment candidate. It covers 60 synthetic products in six categories, three customer approval gates, a reviewer portal, annual Health coverage and optional local Phoenix tracing. Live Ubuntu MaaS acceptance is pending. Use only synthetic data.

- [Ubuntu installation and startup](deployment/ubuntu/UBUNTU-DEPLOYMENT.md)
- [Testing and evaluation](deployment/ubuntu/UBUNTU-TESTING.md)
- [Owner checklist](deployment/ubuntu/OWNER-ACCEPTANCE-CHECKLIST.md)
- [Phoenix operations](deployment/ubuntu/PHOENIX-OPERATIONS.md)
- [Use and attribution](deployment/ubuntu/LICENSING.md)

The deployment guide describes separately distributed ZIPs. For a Git checkout, use the repository root as the source directory and the approved repository installation option if no wheelhouse is available. Earlier design and acceptance documents under docs are historical references.

## Run locally

From this repository root with Python 3.13 and uv available:

```powershell
pwsh -File scripts/Setup-Kavach.ps1
pwsh -File scripts/Run-Kavach.ps1
```

Open http://127.0.0.1:8501 for the offline synthetic chat. For Ollama or the CLI, follow the [Windows guide](docs/acceptance/WINDOWS-MANUAL-TEST-GUIDE.md).

- [Architecture](docs/architecture/KAVACH-DESIGN.md)
- [Manual test catalogue](docs/acceptance/MANUAL-TEST-CASES.csv)
- [Agent traces and verification](docs/acceptance/AGENT-ORCHESTRATION-VERIFICATION.md)
- [Ubuntu MaaS acceptance](docs/acceptance/UBUNTU-MAAS-ACCEPTANCE-GUIDE.md)

Business, checkpoint and memory databases, execution logs and certificates live in the ignored runtime directory.
