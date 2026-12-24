# Diagnostics
Use the deployment session setup. Inspect `bash "$D/status.sh"` and `ss -ltn`. Never share environment dumps, configuration values, process environments, exception bodies or DB contents.

- Preflight failures require the approved CPU, CPython, venv support, private writable local filesystem with locking, free ports and working pidfds. Resolve quotas and permissions with the operator. No sudo needed for the bundle.
- A hash mismatch requires trusted retransmission. A lock mismatch requires a new private state directory and stopped restore. Avoid unpinned installs.
- Provider failure before chat success suggests expired credentials, API prefix, CA, gateway or JSON mode. Verify with the operator. After chat success check embedding support, approved model and dimension. Keep TLS enabled.
- If ingestion fails, verify source checksum, manifest, all 60 PDFs for PDF mode, available memory, batch support and quota. Reconfigure and re-ingest after approved changes.
- Startup may require several minutes. Check credentials interactively and confirm the ingestion stamp. If a tracked process is unhealthy, stop_all.sh and retry. Never kill processes by name. Check any unrelated listener with the host operator.
- Missing traces require checking the correct project, host, private state, disk and status.sh --probe. Escalate any privacy leak immediately. Stop work and secure evidence without collecting raw sensitive values.
- After interrupted regression rerun run_regression.sh then run_golden_eval.sh. Inspect the newest private reports directory. No successful run may be inferred from an incomplete report.
