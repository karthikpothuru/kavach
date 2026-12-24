# Six-hour credentials
Schedule before expiry and any reset. Finish active submissions, capture pending references privately and follow the stopped backup procedure. Use the session exports and a private terminal without recording, debugging or screen sharing.

```bash
bash "$D/stop_all.sh"
bash "$D/rotate_credentials.sh"
bash "$D/check_providers.sh"
bash "$D/start_all.sh"
bash "$D/status.sh"
```

The hidden prompt stages a private replacement, checks structured chat, embedding queries and document dimensions, then atomically replaces maas.key. Failure before replacement retains the previous file, which may already be expired. Obtain a fresh authorized token and retry. After an abrupt interruption use rotate_credentials.sh again to replace any stale staging file. Never print keys. Restarting clears cached credentials. Reauthenticate in both portals and verify pending state as in UBUNTU-RECOVERY.md. A key-only change preserves the ingestion stamp. Use configure.sh and ingest.sh for provider changes.
