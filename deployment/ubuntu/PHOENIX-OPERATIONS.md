# Local Phoenix 23.2.0
The isolated Phoenix interpreter serves loopback 6006 and reserves 4317 for gRPC. Application OTel 1.46.1 and OpenInference conventions 0.1.48 send HTTP protobuf to http://127.0.0.1:6006/v1/traces. Select kavach-351-ubuntu. Inspect only synthetic activity. External resources, telemetry and Langfuse are disabled. Keep access private.

```bash
bash "$D/start_phoenix.sh" --background
bash "$D/status.sh" --probe
```

The probe verifies 80 unique synthetic traces and correlated event IDs by REST. Expect zero drops. Persistent SQLite resides in $KAVACH_HOME/data/phoenix. Check traces after restart. Validate six agents, each gate and reviewer actions with the checklist. Do not export span bodies.

To rehearse an outage, stop_all.sh first, confirm 6006 is unused, then launch start_customer.sh --background and start_reviewer.sh --background individually. Complete a synthetic action. Verify rotating JSONL metadata under data/runtime without copying payloads. Queue capacity is 256 with a 1 MiB rotation threshold and files setting 3. Restart Phoenix as above. Only new spans should arrive. No automatic replay. Stop all and restart normally for planned maintenance. Never use a foreign listener as collector.
