# Windows manual acceptance

**Frozen application** `96253e2` · **Owner execution** Pending

Run from the KAVACH root or the root of the verified conditional source extraction. Use only invented data. Retain a separate runtime for acceptance so existing demo data and release evidence stay intact.

## Activate and verify Ollama

In PowerShell 7:

```powershell
# Open PowerShell from the KAVACH source directory.
if (-not (Test-Path -LiteralPath '.\.venv\Scripts\python.exe')) {
    & .\scripts\Setup-Kavach.ps1
    if ($LASTEXITCODE -ne 0) { throw 'Locked environment setup failed' }
}
. .\.venv\Scripts\Activate.ps1
python --version
$env:PYTHONPATH = (Resolve-Path -LiteralPath '.\src').Path
$env:ANONYMIZED_TELEMETRY = 'False'
$env:KAVACH_RUNTIME = Join-Path (Get-Location).Path (
    'runtime\owner-windows-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
)
$env:KAVACH_RUNTIME
Get-Content -LiteralPath .\config\kavach-ollama.example.yaml

$ollamaUri = 'http://127.0.0.1:11434'
Invoke-RestMethod -Uri "$ollamaUri/api/version" -TimeoutSec 5
$installed = (Invoke-RestMethod -Uri "$ollamaUri/api/tags" -TimeoutSec 5).models.name
if ('qwen2.5:7b' -notin $installed) { throw 'Configured chat model is unavailable' }
if (-not ($installed -match '^nomic-embed-text(?::latest)?$')) {
    throw 'Configured embedding model is unavailable'
}
$installed | Where-Object { $_ -match '^qwen2\.5:7b$|^nomic-embed-text(?::latest)?$' }
```

If the local service is down, start Ollama using the installed application or run `ollama serve` in a separate PowerShell window when no other Ollama instance is listening. If downloads are allowed and a model is absent, provision it using `ollama pull qwen2.5:7b` or `ollama pull nomic-embed-text`, then repeat the check. Record the runtime path for restart. Use it only for this run.

## Probe the configured providers and index

Application startup initializes the three SQLite stores and builds the in-memory Chroma index from the supplied CSV. The browser's first Streamlit session triggers application construction. A process restart rebuilds the index while keeping workflow, gate and transcript data in the same runtime directory. No migration or prebuilt index command is required. The optional probe below exercises the same live model and ingestion constructors without creating a workflow. It builds its own ephemeral index.

```powershell
@'
from pathlib import Path
from insurance_poc.providers.llm import Capability
from kavach.controller import provider_settings
from kavach.enquiry import Enquiry

settings = provider_settings(Path("config/kavach-ollama.example.yaml"))
app = Enquiry(settings, offline=False)
try:
    reply = app.model.structured(
        "Return ready=true as a structured acceptance probe.", {}, Capability
    )
    assert reply.ready
    dimensions = len(app.embedding.embed_query("synthetic insurance readiness"))
    assert dimensions == 768 and app.ingestion.report.indexed_count == 60
    print({
        "chat_provider": app.model.provider,
        "chat_model": app.model.model_name,
        "embedding_provider": settings.embedding.provider,
        "embedding_model": settings.embedding.model,
        "dimensions": dimensions,
        "indexed_entries": app.ingestion.report.indexed_count,
        "structured_ready": reply.ready,
    })
finally:
    app.close()
'@ | python -
if ($LASTEXITCODE -ne 0) { throw 'Live Ollama acceptance probe failed' }
```

## Run and stop

Start the live chatbot from the PowerShell window where the runtime is set:

```powershell
& .\scripts\Run-Kavach.ps1 -ProviderConfig .\config\kavach-ollama.example.yaml -Port 8501
```

Open `http://127.0.0.1:8501`. Run the [manual test cases](MANUAL-TEST-CASES.csv) and use the [orchestration guide](AGENT-ORCHESTRATION-VERIFICATION.md) for trace evidence. To test REVIEW approval or rejection, an operator must first inject an owner-controlled synthetic reviewer secret into the Streamlit process environment as `KAVACH_REVIEWER_KEY`, then start the server. The UI prompts for that same value through a password field. Leave the value out of evidence and command history.

To run the separate live CLI, open a second PowerShell window and use an independent CLI runtime. The CLI creates a fresh conversation and `/state` shows the current workflow controls. For enquiries, type the prompt as text. Business actions use JSON events. The CLI has no resume-credential input.

```powershell
# Open PowerShell from the KAVACH source directory.
. .\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Resolve-Path -LiteralPath '.\src').Path
$env:ANONYMIZED_TELEMETRY = 'False'
$cliRuntime = Join-Path (Get-Location).Path (
    'runtime\owner-cli-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
)
python -m kavach.cli --live --provider-config .\config\kavach-ollama.example.yaml --runtime $cliRuntime
```

Type `/quit` in the CLI and press **Ctrl+C** in the Streamlit server terminal after the current action settles. Use the same recorded `KAVACH_RUNTIME` and startup command for restart testing. Keep the three SQLite databases, logs and certificates together. A separately managed Ollama service can remain running.

## Shared fixtures and case order

- **Profile A** — First name `Demo`, last name `Customer`, DOB equal to today's UTC date minus 35 years, phone `9000000000`, email `demo@example.test`. Copy the date from `[DateTime]::UtcNow.AddYears(-35).ToString('yyyy-MM-dd')`.
- **Profile R** — First name `Demo`, last name `Senior`, DOB equal to today's UTC date minus 56 years, phone `9000000001`, email `senior@example.test`. Use a separate synthetic profile for the age rejection run.
- **Offer A** — `NTL-PURE-106`, UIN `NTL949N90V01`, INR 5,000,000 over 30 years. At age 35 expect INR 11,000.00 annually or INR 916.67 monthly without riders. Adding `accidental-death` gives INR 12,500.00 annually or INR 1,041.67 monthly.
- **Default proposal** — Monthly without rider, one nominee named `Demo Nominee` at 100%, check **Confirm synthetic proposal declarations**, leave the review flag clear.
- **Happy path** — MT-01 → 02 → 03 → 04 → 05 → 08 → 12 → 13 → 14 → 15 → 18 → 19 → 20. MT-24 covers isolation, MT-25 covers prompt injection, and MT-26 checks unknown-payment reconciliation. Run branches in separate **New chat** threads and rebuild their stated prerequisites. **New chat** shares the owner profile. Use a separate browser profile or private session for independent owner B.
- Quoted chatbot text identifies exact stable messages where useful. Other expected results describe cards, buttons or states. Treat timings, IDs, dates and provider wording as variable. UI captions title-case the state codes shown in the CSV.

## Inspect counts without changing workflow data

With the same `KAVACH_RUNTIME` set, this read-only SQLite check prints workflow IDs, states and record counts. In a shared test runtime, compare the row for the current workflow before and after each action.

```powershell
@'
import os
import sqlite3
from contextlib import closing
from pathlib import Path

db = Path(os.environ["KAVACH_RUNTIME"], "kavach_business.db").resolve()
with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
    for row in conn.execute("""
        SELECT w.id, w.status, w.version,
               (SELECT COUNT(*) FROM approvals a WHERE a.workflow_id=w.id AND a.version=w.version AND a.gate IN ('G01','G02','G03')),
               (SELECT COUNT(*) FROM payments p WHERE p.workflow_id=w.id),
               (SELECT COUNT(*) FROM payments p WHERE p.workflow_id=w.id AND p.status='SUCCESS'),
               (SELECT COUNT(*) FROM policies p WHERE p.workflow_id=w.id)
        FROM workflows w ORDER BY w.rowid
    """):
        print(dict(zip(("workflow", "state", "version", "customer_gate_decisions",
                        "attempts", "successful_payments", "policies"), row)))
'@ | python -
```

## Manual stale-gate check through the application controller

The browser hides superseded gate controls. To check rejection of an actual old event, use a separate synthetic runtime and the implemented controller. The following is an owner test procedure, with no edits to code or storage. Start an interactive Python prompt in the activated Windows shell using `python`, then paste this block in one entry. The probe uses the configured Ollama providers and closes them on exit.

```python
exec("""
from pathlib import Path
from datetime import datetime, timezone
from tempfile import mkdtemp
from kavach.controller import Controller, command_from_view, provider_settings
from kavach.repository import unique_id
runtime = Path("runtime")
runtime.mkdir(exist_ok=True)
app = Controller(Path(mkdtemp(prefix="owner-stale-", dir=runtime)), offline=False,
                 settings=provider_settings(Path("config/kavach-ollama.example.yaml")))
try:
    thread, token = app.new_chat()
    offer = app.enquiry.product("NTL-PURE-106")
    today = datetime.now(timezone.utc).date()
    try:
        dob = today.replace(year=today.year - 35)
    except ValueError:
        dob = today.replace(year=today.year - 35, day=28)

    def send(kind, payload=None):
        event = {"kind": kind, "command": command_from_view(
            thread, app.controls(token, thread), unique_id())}
        if payload is not None:
            event["payload"] = payload
        response = app.handle(token, thread, event)
        assert response.component.kind != "ERROR_CARD", response.text

    def decide(gate, action):
        return app.handle(token, thread, {"kind": "approval", "payload": {
            **gate, "event_id": unique_id(), "action": action}})

    send("select", {"product_id": offer.doc_id, "product_version": offer.version})
    send("profile", {"first_name": "Demo", "last_name": "Customer",
                     "dob": dob.isoformat(), "phone": "9000000000", "email": "demo@example.test"})
    send("quote", {"product_id": offer.doc_id, "product_version": offer.version,
                   "coverage": offer.coverage, "term_years": offer.term_years,
                   "frequency": "monthly", "riders": []})
    quote_id = app.controls(token, thread)["quote_id"]

    def draft(name):
        send("proposal", {"quote_id": quote_id, "nominees": [{"name": name, "share": "100"}],
                          "declarations_confirmed": True, "requires_review": False})
        send("submit")
        return app.controls(token, thread)["gate"]

    old_gate = draft("Demo Nominee")
    assert decide(old_gate, "modify").component.kind != "ERROR_CARD"
    current_gate = draft("Revised Nominee")
    rejection = decide(old_gate, "approve")
    assert rejection.component.code == "STALE_GATE"
    assert app.controls(token, thread)["gate"] == current_gate
    print(rejection.component.code, rejection.text, "Current revision:", current_gate["proposal_version"])
finally:
    app.close()
""")
```

Exit Python with `exit()`. Record the rejection and retained revision only. Keep credentials, gate payloads and any resume indicator out of screenshots or shared evidence.
