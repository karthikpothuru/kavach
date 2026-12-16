# KAVACH developer guide

## Windows offline setup

Work from the KAVACH repository root. The package requires Python 3.13 and access to a trusted Python package index or wheel cache at setup. The offline application does not need a model or a network connection after installation.

```powershell
pwsh -File scripts/Setup-Kavach.ps1
pwsh -File scripts/Run-Kavach.ps1
pwsh -File scripts/Test-Kavach.ps1
```

The Streamlit server binds to `127.0.0.1`. For the shared CLI, set `PYTHONPATH` to `src` and run `python -m kavach.cli` with the virtual environment interpreter. Enter `/state` to read the active controls. Natural-language messages route or answer questions. JSON events submit explicit actions. The CLI fills a missing workflow command from the current view. Gate events carry the entire displayed gate payload and require an explicit action and event ID.

```json
{"kind":"select","payload":{"product_id":"NTL-PURE-106","product_version":"<verified version from the enquiry response>"}}
```

## Windows with Ollama

Confirm a local Ollama service is running with the models in `config/kavach-ollama.example.yaml`. Use `pwsh -File scripts/Run-Kavach.ps1 -ProviderConfig config/kavach-ollama.example.yaml`. The index is ephemeral and rebuilt for the selected ingestion mode and embedding model. The deployment check records the model, dimensions, provider identity, structured output probe and workflow separately. The training corpus is the only permitted provider content.

## Ubuntu 22.04 with enterprise MaaS

Use Python 3.13.5, Bash and an approved package index or wheel cache. The Linux lock excludes the Hugging Face model stack. Configure a compatible HTTPS endpoint and approved model IDs using a private copy of `config/kavach-maas.example.yaml`. Inject credentials via the approved environment or rotating secret file. Use `MAAS_API_KEY_SOURCE=file` and `MAAS_API_KEY_FILE` for a protected external file, or `MAAS_API_KEY` for controlled environment injection. Keep TLS verification enabled and provide a trusted CA bundle if the service requires one. Do not copy active credentials into sources or the archive.

```bash
bash scripts/setup-kavach.sh
bash scripts/run-kavach.sh config/kavach.local.yaml
bash scripts/test-kavach.sh
```

Environment rotation or reset can remove the SQLite state and stored certificates. Backup persistence requires a separately approved, protected location. Verify provider connectivity and model identity before starting a rehearsal. Restart each local app after changing provider or model settings. Do not use the inherited Lab 1 training-only TLS exception for KAVACH.

## Persistence and recovery

Runtime paths contain `kavach_business.db`, `kavach_checkpoints.db`, `kavach_memory.db`, an execution JSONL and certificates. Each store has its own transaction boundary. SQLite opens or initializes its supported version at startup and rejects unknown schema versions. Preserve the databases and certificates together for a demo restart. Do not delete an active mock payment ledger. Use the workflow recovery controls for unknown results, pending approvals or a certificate failure. The scoped transcript retains up to 80 turns and scoped enquiry summaries expire after seven days. A new chat starts a new thread. It retains other owned threads until their own lifecycle or any explicit administrative reset.

## Verification

Run the full suite using an isolated workspace pytest base directory and no live markers. The full coverage command includes both packages, `insurance_poc` and `kavach`. The standalone KAVACH golden catalogue is executable with `python -m evals.kavach_golden`; tests execute each case and `python -m scripts.summarize_kavach_golden` summarizes observed JUnit records. Fresh live credentials and actual MaaS execution are required to establish remote acceptance. No remote requirement is inferred from offline success.
