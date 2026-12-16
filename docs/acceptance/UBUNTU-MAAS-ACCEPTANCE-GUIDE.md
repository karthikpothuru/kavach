# Ubuntu 22.04 MaaS acceptance

**Owner execution** Pending. Use the verified conditional source package, an approved Ubuntu 22.04 x86-64 training runtime, Python 3.13.5, Bash and uv. Use enterprise MaaS for both chat and embeddings. The process uses TLS, no Docker, no GitHub checkout and no local model download. Bind Streamlit to loopback and use the training platform's approved tunnel or port-forward if the browser is elsewhere.

## Receive the frozen package

In a restricted runtime, use approved file transfer for the conditional ZIP and matching sidecar if your operator provides them. Run from the directory containing both. If the platform supplies a verified checkout of this public snapshot, use that source root and start with the platform and Python checks.

```bash
sha256sum -c KAVACH-v3.0-conditional-source.zip.sha256
root="$(mktemp -d "$PWD/kavach-owner-XXXXXX")"
unzip -q KAVACH-v3.0-conditional-source.zip -d "$root"
cd "$root"
sha256sum -c RELEASE-SHA256SUMS.txt
. /etc/os-release
printf '%s %s\n' "$NAME" "$VERSION_ID"
uname -m
python3.13 --version
uv --version

```

The frozen ZIP SHA-256 is `438090e5090d2aa244da06c8030915edf99b797c7fa759e129e3995f13c2e5d6`. The package contains source and hash-locked requirements, with dependencies supplied by the approved Python registry or a pre-provisioned wheelhouse. Check for the approved interpreter before setup. The setup script explicitly disables downloading Python.

With approved package registry access:

```bash
bash scripts/setup-kavach.sh 3.13.5
```

Alternatively, with a pre-provisioned wheelhouse and no registry access, set `WHEELHOUSE` to the operator-provided directory and run:

```bash
uv venv --no-python-downloads --python 3.13.5 .venv
uv pip install --python .venv/bin/python --no-index --find-links "$WHEELHOUSE" \
  --require-hashes -r requirements/kavach-ubuntu.lock
uv pip check --python .venv/bin/python
```

Choose one install path. Do not bypass hash verification or substitute unpinned packages to resolve a missing wheel. The Ubuntu lock excludes the local model stack.

## Configure providers and credential rotation

```bash
cp config/kavach-maas.example.yaml config/kavach.local.yaml
nano config/kavach.local.yaml

```

In the private config copy, replace `maas.base_url` with the operator-approved HTTPS OpenAI-compatible base URL, including its version path if supplied. Set `llm.model` and `embedding.model` to the provisioned model IDs. Keep both provider fields `maas`, `application.environment: development`, `maas.verify_ssl: true`, and automatic embedding dimensions unless the operator specifies a validated dimension. The template selects JSON mode and suppresses a temperature argument. If the gateway needs a private trusted CA, set `maas.ca_bundle` to the approved CA file. The transport does not inherit proxy variables and does not follow redirects. A connectivity or certificate issue is a gate blocker to raise with the operator.

Prefer a regular credential file already provisioned by the platform's approved secret mechanism outside the checkout. It must be owned by the application user, have mode 0600 or stronger, and be reachable directly without a symlink at the file path. Enter only its path in the commands below. Never paste credential contents into the YAML or shell history.

```bash
read -r -p 'Approved credential file path: ' MAAS_API_KEY_FILE
export MAAS_API_KEY_FILE
export MAAS_API_KEY_SOURCE=file
export MAAS_API_KEY_RELOAD_SECONDS=30
export MAAS_API_KEY_EXPECTED_TTL_SECONDS=21600
stat -c 'type=%F mode=%a owner_uid=%u' -- "$MAAS_API_KEY_FILE"
id -u
export KAVACH_RUNTIME="$PWD/runtime/owner-maas"
export PYTHONPATH="$PWD/src"
export ANONYMIZED_TELEMETRY=False

```

If the approved launcher only supports injecting `MAAS_API_KEY` into the process environment, use `MAAS_API_KEY_SOURCE=env` and have the platform supply the value. Restart the app after environment-only rotation because the process reads its environment credential at configuration construction. File mode reloads on provider requests after the configured interval and can re-read on credential rejection. Ask the secret broker to replace the regular file safely at the same path. To establish rotation, keep the same process running across the replacement, wait at least the configured interval before sending another request and record successful pre/post probes. Obtain sanitized platform evidence that the post-rotation request used the newly provisioned credential, or run after the old credential has been retired. Two successful probes while both credentials remain valid are insufficient to prove replacement. The six-hour TTL warning is an advisory timer.

## Run live probes and the chatbot

Use this probe against the configured client. It pauses between calls for operator-managed file rotation. In environment-only mode, omit the pause and run it again in a newly launched process after the platform supplies the replacement credential.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from insurance_poc.providers.llm import Capability
from kavach.controller import provider_settings
from kavach.enquiry import Enquiry

settings = provider_settings(Path("config/kavach.local.yaml"))
app = Enquiry(settings, offline=False)
def probe(label):
    ready = app.model.structured(
        "Return ready=true as a structured acceptance probe.", {}, Capability
    )
    dimension = len(app.embedding.embed_query("synthetic insurance readiness"))
    indexed = app.ingestion.report.indexed_count
    assert ready.ready and dimension > 0 and indexed == 60
    assert dimension == app.ingestion.report.dimensions
    print({"phase": label, "chat_provider": settings.llm.provider,
           "chat_model": settings.llm.model, "embedding_provider": settings.embedding.provider,
           "embedding_model": settings.embedding.model, "embedding_dimensions": dimension,
           "indexed_entries": indexed, "structured_ready": ready.ready})
try:
    probe("before_rotation")
    with open("/dev/tty", encoding="utf-8") as terminal:
        print("After approved file replacement and at least 30 seconds, press Enter.", flush=True)
        terminal.readline()
    probe("after_rotation")
finally:
    app.close()
PY

```

Start Streamlit. Its first browser session initializes SQLite and the ephemeral index. Keep the same runtime and config for restart testing.

```bash
bash scripts/run-kavach.sh config/kavach.local.yaml

```

Open the approved forwarded address for loopback port 8501. Run the happy path MT-01 through MT-20 in the [case catalogue](MANUAL-TEST-CASES.csv), following the happy-path sequence in the [Windows guide](WINDOWS-MANUAL-TEST-GUIDE.md). Also run MT-16, MT-17 and MT-21 on independent conversations. Check actual error and recovery behavior before retrying. To run the live CLI from a second shell with the same approved credential configuration, use a separate runtime:

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python -m kavach.cli --live --provider-config config/kavach.local.yaml \
  --runtime "$PWD/runtime/owner-maas-cli"

```

Use Ctrl+C to stop Streamlit after actions settle or /quit in the CLI. Keep the virtual environment, package, runtime databases, certificates and protected evidence location distinct.

## Six-hour environment reset

Before reset, export only the sanitized evidence through the approved transfer channel. The sandbox may remove the extraction, virtual environment, private config, runtime databases and certificates. Re-transfer the ZIP and sidecar, verify them, re-create the environment, and provision fresh credentials in the new sandbox. Application restart testing within a sandbox uses the same runtime path and private resume credential. A fresh sandbox cannot resume the old workflow unless an approved persistent runtime or backup was arranged. If one is authorized, stop both clients and follow the platform's SQLite-safe backup and restore procedure for the business, checkpoint and memory stores plus certificates. Otherwise report fresh bootstrap separately from restart and leave cross-reset recovery pending if required by the platform.

## Remote acceptance evidence

| Gate | Expected evidence |
| --- | --- |
| Platform and artifact | Ubuntu 22.04, x86-64, Python 3.13.5, ZIP and internal hash verification, lock install, dependency check, no Docker or GitHub checkout |
| Provider identity and TLS | Approved live MaaS chat and embedding model IDs, structured ready result, observed consistent dimension and 60 indexed policies in CSV mode, TLS verification in force |
| End-to-end workflow | Cited enquiry, owned profile, deterministic quote, proposal, parallel underwriting, G01/G02/G03, one successful mock payment, one policy, one training certificate |
| Failure and restart | Failed attempt with explicit retry, duplicate prevention and read-only ledger counts, restored pending gate and transcript after clean restart with same runtime |
| Rotation and sandbox constraint | Pre/post gate times, secret-broker confirmation without values, observed request success after rotation, old-credential retirement or sanitized platform audit, and reset/rebootstrap or authorized persistent-path outcome |
| Owner verdict | Date, authorized environment, run/case IDs, sanitized monitor/JSONL references, per-gate Pass/Fail/Blocked and any limitations |

An offline pass or a default local provider is not evidence of MaaS acceptance. Record a provider fallback as a limitation and retain the separate successful structured and embedding probes. Never attach the credential file, authorization headers, reviewer secret or resume credential.
