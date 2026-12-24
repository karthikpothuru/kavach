# Recovery before reset
Use the deployment guide session exports in every shell. Stop new work before the six-hour boundary. Record non-sensitive workflow references privately. Arrange authorized encrypted off-host transfer or confirmed persistent storage first. Neither home nor /tmp is guaranteed to survive.

```bash
bash "$D/stop_all.sh"
bash "$D/status.sh"
read -r -p "Private approved backup parent (absolute existing directory) " STORE
SNAP="$STORE/kavach351-$(date -u +%Y%m%dT%H%M%SZ)"
bash "$D/backup_runtime.sh" "$SNAP"
sha256sum "$SNAP/inventory.json"
```

Verify no untracked writers or shared deployments use this state. The stopped snapshot copies data including business SQLite, LangGraph checkpoints, audit and certificate artifacts, Phoenix and fallback files when present. SQLite integrity and before/after SHA-256 comparisons must succeed. Record the inventory digest independently. Treat snapshots as sensitive. Transfer only through approved channels. Do not copy provider files, keys or venvs. Keep the original snapshot intact. Never copy open databases manually.

After reset repeat transfer verification, extraction and session setup from the deployment guide. Select a fresh unused state path even if the old one remains.

```bash
export KAVACH_HOME="$B/recovered-$(date -u +%Y%m%dT%H%M%SZ)"
bash "$D/preflight.sh" --wheelhouse "$B/wheels"
bash "$D/install.sh" --wheelhouse "$B/wheels"
read -r -p "Authorized snapshot directory " SNAP
sha256sum "$SNAP/inventory.json"
```

Compare to the separately trusted digest before continuing.

```bash
bash "$D/restore_runtime.sh" "$SNAP"
bash "$D/configure.sh"
bash "$D/check_providers.sh"
bash "$D/ingest.sh"
bash "$D/start_all.sh"
bash "$D/status.sh" --probe
```

Use identical approved settings and fresh credentials. Reauthenticate, reopen the owned conversation or pending proposal, verify its version, Restore pending approval when offered, and recheck the reviewer queue. Verify certificates, payment counts and historical traces before continuing. Stop on missing records or integrity differences. Never resubmit a payment to check recovery. Without an authorized snapshot after a reset, initialize a fresh synthetic lab and report loss of continuity.
