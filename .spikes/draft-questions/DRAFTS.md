# Spike 9 drafts and the owner's verdicts

## 1. According to the schema, which column in the `orders` table is used to link an order back to a specific customer?
- Source: Meridian Order Schema
- Required terms: orders, customer_id, references (all in the text: yes)
- Answer: The `customer_id` column in the `orders` table references the `customers` table.
- Verdict: Drop: same as rag_meridian_relation

## 2. What are the key differences between the procedure used during a training drill and the actual recovery procedure?
- Source: Helios Bridge Training Drill Card
- Required terms: drill-only-00, console A, Helios Bridge manual, different key/console (all in the text: NO)
- Answer: During a drill, operators use the practice key 'drill-only-00' at console A. The real recovery procedure is found in the Helios Bridge manual and uses a different key and a different console.
- Verdict: Drop: same as rag_hard_helios_drill_key; terms not in the source

## 3. Who is the on-call lead for the 'edge-delta' node, and which team owns that node?
- Source: Edge Fleet Ownership Register
- Required terms: edge-delta, on-call lead, team (all in the text: yes)
- Answer: Jonas Weber (Team Heron)
- Verdict: Edit: terms Team Heron, Jonas Weber. Added as rag_edge_delta_owner

## 4. According to this addendum, what are the specific requirements for escalating an EU export delay, including the time limit and the required contact person?
- Source: Northwind EU Retention Addendum
- Required terms: 8 minutes, regional privacy officer, EU export delay (all in the text: yes)
- Answer: An EU export delay must be escalated after 8 minutes to the regional privacy officer.
- Verdict: Drop: same as rag_hard_northwind_eu_escalation

## 5. What was the timestamp, specific sensor, temperature reading, and pressure when the device first entered a 'critical' status?
- Source: Vega Telemetry Table
- Required terms: timestamp, sensor, temperature_c, pressure_bar (all in the text: yes)
- Answer: VEGA-VX09-914,2027-04-08T09:15:00Z,VX-09,91.4,1.37
- Verdict: Edit: terms VX-09, 91.4, 1.37. Added as rag_vega_first_critical

## 6. According to the Access matrix, what are the differences in permissions for 'Export' and 'Delete' actions between an Analyst, a Data Steward, and an Auditor?
- Source: Northwind Retention Policy
- Required terms: Analyst, Data steward, Auditor, Export permission status (Yes/No/etc.) (all in the text: NO)
- Answer: Analysts can Export but cannot Delete. Data Stewards have full rights (Search, Export, Delete). Auditors can Search but are restricted from both Export and Delete.
- Verdict: Edit: narrowed to the auditor. Added as rag_policy_auditor_access

## 7. What are the specific requirements for maintaining the bridge during observation mode and what steps must be followed during the final handoff?
- Source: Helios Bridge Long Context
- Required terms: observation mode, twenty-two minutes, compare three samples, alarm counter stays at zero (0) (all in the text: NO)
- Answer: After recovery, the bridge must remain in observation mode for twenty-two minutes. During this time, the operator must compare three samples, ensure the alarm counter remains at zero, and confirm that east-loop vibration is below the yellow threshold. The final handoff requires the outgoing operator to name the active pump, the incoming operator to repeat the recovery status, and both individuals/
- Verdict: Edit: narrowed to one fact. Added as rag_helios_observation

## 8. According to the configuration, what are the specific settings for retries and request timeouts for the quasar-gateway service?
- Source: Quasar Gateway Configuration
- Required terms: quasar-gateway, request_timeout_seconds, retry, delays_seconds (all in the text: yes)
- Answer: The request timeout is 11 seconds. The retry mechanism uses 3 attempts with delay intervals of -1, -3, and -9 seconds.
- Verdict: Drop: wrong answer (delays -1, -3, -9 s; the source says 1, 3, 9)

## 9. According to the incident timeline, what was the root cause of the service disruption, and how long did it take from the initial detection of the failure until traffic was fully recovered?
- Source: Incident 482 Timeline
- Required terms: root_cause, detection-to-mitigation time (all in the text: yes)
- Answer: The root cause was that automatic renewal was disabled during a previous migration. It took 14 minutes (from 14:02:00Z to 14:16:00Z) for traffic to recover.
- Verdict: Drop: terms are field names; repeats existing questions

## 10. According to the Canary Vault Security Memo, what is the required rotation frequency for credentials, and what specific quorum or process must be followed to successfully activate a rotation?
- Source: Canary Vault Security Memo
- Required terms: 19 hours, two security operators (all in the text: yes)
- Answer: Credentials rotate every 19 hours. Activation requires an approval quorum of two security operators.
- Verdict: Drop: same as rag_canary_rotation

## 11. What are the date, time, location, and shared codename for the upcoming project review?
- Source: Project Sol Multilingual Notes
- Required terms: Friday, 16:30 UTC, Sala Azul, Lumen-27 (all in the text: yes)
- Answer: The review is scheduled for Friday at 16:30 UTC in Sala Azul. The shared codename for the project is Lumen-27.
- Verdict: Drop: same as rag_sol_review and rag_sol_codename

## 12. What are the specific technical details (such as port number, health check endpoint, and certificate rotation schedule) of Orchid Relay v1, and what crucial warning is provided regarding their use?
- Source: Orchid Relay v1 Retirement Notice
- Required terms: TCP port 7080, /healthz, 30 days, Do not use these values (all in the text: yes)
- Answer: Orchid Relay v1 listened on TCP port 7080 and exposed its health check at /healthz. Certificates for v1 rotated every 30 days, but the document warns that users should not use these specific values for the current Orchid Relay.
- Verdict: Drop: same as rag_hard_orchid_v1_port

## 13. What are the mandatory prerequisites that must be met before the archive operator signs the nightly ledger?
- Source: Aurora Observatory Notes
- Required terms: archive operator, nightly ledger, checksum report, thermal drift report (all in the text: yes)
- Answer: The archive operator can only sign the nightly ledger after both the checksum report and the thermal drift report show green status.
- Verdict: Keep. Added as rag_aurora_ledger

## 14. What are the mandatory preconditions and procedural steps required for a successful production restoration using the Atlas Backup Runbook, including verification criteria and approval requirements?
- Source: Atlas Backup Runbook
- Required terms: incident commander, RST-, quarantine namespace, object count match (verification report) (all in the text: NO)
- Answer: Before a production restore can begin, the incident commander must approve it, and the linked change ticket must use the prefix `RST-`. The restoration process requires restoring first into the quarantine namespace. Promotion from this staging area is only allowed after both the object count and the manifest checksum match the verification report.
- Verdict: Drop: same as rag_atlas_restore; terms not in the source

## 15. If I need to start a replacement for my Cinder reader, what form do I submit, and what are the two required attachments? What happens if either of those attachments is missing?
- Source: Cinder Device FAQ
- Required terms: CR-17, diagnostic bundle, serial-number photograph (all in the text: yes)
- Answer: You must submit form CR-17. You must attach both the diagnostic bundle and a serial-number photograph. If either attachment is missing, your request will return to you without entering the hardware queue.
- Verdict: Drop: same as rag_cinder_replacement

## 16. What is the mandatory three-step restart sequence after the pressure gate opens, and what specific key/console combination must be used if automatic recovery fails?
- Source: Helios Bridge Long Context
- Required terms: coolant pump, relay bank, telemetry uplink, quartz-echo-91 (all in the text: yes)
- Answer: The restart sequence is: 1. start the coolant pump, 2. energize the relay bank, and 3. enable the telemetry uplink. If automatic recovery fails, enter the key quartz-echo-91 at console B.
- Verdict: Drop: same as rag_helios_sequence and rag_helios_recovery

## 17. What is the default TCP port and readiness endpoint for the Orchid Relay?
- Source: Orchid Relay Atomic Fact
- Required terms: 7443, /readyz (all in the text: yes)
- Answer: The Orchid Relay listens on TCP port 7443 by default, and its readiness endpoint is /readyz.
- Verdict: Drop: same as rag_orchid_port

## 18. Describe the complete process—including input preparation, failure handling, and execution—that occurs when `LatticeService.fetch(ticket_id)` is called.
- Source: Lattice Service Source
- Required terms: normalize_ticket, CircuitBreaker, transport, clean (all in the text: yes)
- Answer: The `LatticeService` first calls `normalize_ticket` to clean and uppercase the input `ticket_id`. It then checks the circuit breaker status (implicitly or explicitly) before passing the cleaned ID (`clean`) to the underlying transport adapter's `get()` method. This retrieval attempt uses a timeout value derived from the configured circuit breaker.
- Verdict: Drop: the answer hedges, and the question is vague

## 19. Describe the complete procedure for both safely shutting down and restarting the Pulsar Controller, ensuring all required timing steps and critical safety checks are included.
- Source: Pulsar Web Manual
- Required terms: Safe shutdown, Restart, Amber lamp check, Feed valve operation (timing) (all in the text: NO)
- Answer: For safe shutdown, one must close the feed valve, wait until the status lamp turns amber, and then turn the main isolator to OFF. For restarting, hold the reset key for three seconds, and then slowly reopen the feed valve over ten seconds. Crucially, never bypass the amber-lamp check.
- Verdict: Drop: same as rag_pulsar_shutdown; terms not in the source

## 20. If a customer needs to replace their cracked reader, what is the required RMA number, what courier service was used, and what condition must be met before the replacement ships?
- Source: Blue Finch Support Conversation
- Required terms: RMA-82, Parcel Kite, serial photograph (all in the text: yes)
- Answer: The RMA number is RMA-82. The courier selected was Parcel Kite with priority service. The replacement ships only after the serial photograph is approved.
- Verdict: Drop: same as rag_blue_finch_rma
