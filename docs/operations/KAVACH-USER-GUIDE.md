# KAVACH training user guide

KAVACH demonstrates a synthetic India/INR insurance workflow. It never charges an account or provides coverage. Use invented details and an email under `.test`.

1. Ask “Find pure term policies for 30 years.” Search or compare policies using product IDs, UINs, terms and coverage limits.
2. Select `NTL-PURE-106` in the catalogue control. Enter a synthetic profile born on 1991-12-16. Use a synthetic mobile number such as `9000000000` and `demo@example.test`.
3. Choose monthly frequency, calculate the quote and enter one or more synthetic nominees whose shares total 100. Save and submit the proposal.
4. Review each current proposal and gate. At G01, approve, modify or cancel. At G02, read the declaration and choose consent or decline. At G03, explicitly authorize the simulated installment. You can ask a read-only policy question while a decision is pending.
5. Run the authorized mock payment. If the outcome is unknown, use reconciliation before attempting another payment. A failed attempt requires a new explicit retry. Interest, taxes and real payment data are outside the demonstration.
6. Issue the synthetic policy and generate its certificate. Download or regenerate the same certificate from the current policy. Ask about issued wording using the inline servicing form.

The optional monitor shows sanitized agent, node, action and outcome events. Use the sidebar to start or switch a conversation. To return after a session closes, save the synthetic resume credential locally and enter it in the Resume control. Keep it private within the demo. The credential scopes access to conversations and synthetic profiles.

A reviewer flag or coverage of INR 20 million opens an additional demo reviewer gate. Only an operator-configured synthetic reviewer key can resolve that gate. Mandatory underwriting failures stay ineligible. While the mock payment result is unknown, reconciliation controls remain available and operations that would spend again are blocked.
