# Validation protocol
Run from the extracted source using the session exports in UBUNTU-DEPLOYMENT.md. Preserve test reports privately and record Python, OS, release hashes and UTC timestamps.

```bash
bash "$D/stop_all.sh"
bash "$D/run_regression.sh"
bash "$D/run_golden_eval.sh"
```

Regression runs Ruff, five separate deployment checks and six groups of the unchanged offline pytest inventory in two workers. Check $KAVACH_HOME/reports/run_regression-*/result.json, all.xml, inventory.json and coverage.json. Require zero errors, 1,685 nodes including any documented platform skip, 480 lifecycle cases, at least 90% combined coverage and investigate any decrease from Windows 91.44%. The 22 live markers are separate from offline regression and may require other providers. Never enable cloud tests implicitly.

The second command checks 162 Lab 1 executions and maps 1,698 provenance rows to 1,187 distinct cases using the latest regression. Expect 1,184 offline and three browser cases awaiting independent evidence. Historical PASS fields are provenance only. For UXOBS-G12 inspect widths 1440, 1024 and 390 for keyboard focus, clipping and duplicate events. For G15 exercise approve, reject and request information with remarks, draft preservation and stale version rejection. For G21 restart during referral and confirm trace continuity, wait segmentation and no duplicate effect. Record each manually. No automatic credit from another host.

For live validation configure approved models, probe, ingest CSV and start both portals. Complete OWNER-ACCEPTANCE-CHECKLIST.md. Stop, repeat configure with pdf and CHANGE, probe and ingest again. Confirm section/page citations and 60 products. Test both disabled collector and restored Phoenix per PHOENIX-OPERATIONS.md. Compare results by policy_id with docs/v3.5/evidence/CATALOGUE-AUDIT.csv. No customer data or raw trace export.
