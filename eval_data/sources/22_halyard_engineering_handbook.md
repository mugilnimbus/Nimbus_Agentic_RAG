# Halyard Platform Engineering Handbook

Marker: HALYARD-HANDBOOK-LONG.

This handbook describes how the Halyard Platform group builds, ships, and runs the services that carry the Quillon API. It is written for new engineers and for people who rotate onto the on-call roster. Every number in this handbook is a current standard. If a team wants to change one, the team must file a change with the Release Council.

## 1. Working Agreements

### 1.1 Team Structure

The Halyard Platform group has four squads: Tidewater (runtime), Brackish (data), Skerry (tooling), and Lanyard (security). Each squad has a lead and a deputy. The group is managed by Ingrid Valdespino, who reports to the head of engineering. Squads plan in six-week cycles, and every cycle ends with a demo on a Friday.

New engineers spend their first two weeks in a pairing rotation. During that time they ship at least one small change from each squad. The goal of the rotation is to show a new engineer how the squads depend on each other, not to measure speed.

### 1.2 Communication Rules

The group uses three channels. The first channel is for announcements and has no replies. The second channel is for questions and is read by all four squads. The third channel is for live incidents and is described in section 5. Engineers must not discuss an incident in the question channel, because the people who need the information may not read it.

Meetings are short by default. A standing meeting that has no agenda two weeks in a row is cancelled. Design reviews are written first and discussed second. The author sends a document at least two working days before the review, and reviewers add comments before the meeting starts.

### 1.3 Code Review

Every change needs one approving review from an engineer outside the author's pair. A change that touches the Quillon billing path needs two reviews. Reviewers should answer within one working day. If a review waits longer than that, the author may ask the squad lead to assign another reviewer.

Reviewers look at correctness first, then tests, then naming. Style questions that a formatter can settle are not review comments. The formatter runs in the pre-commit hook and again in the build pipeline, so a style problem never reaches a reviewer.

## 2. Build and Test

### 2.1 The Build Pipeline

The build pipeline is called Loomwright. It starts when an engineer pushes a branch. Loomwright runs four stages in a fixed order: lint, unit tests, integration tests, and packaging. A failure in any stage stops the run. Loomwright then posts the failing stage and the first error line to the branch page.

Unit tests must finish in under ninety seconds for a single service. A service that exceeds this budget gets a ticket from the Skerry squad, and the owning squad has one cycle to fix the problem. Integration tests use a throwaway environment that Loomwright creates for each run and deletes when the run ends.

### 2.2 Build Cache

Loomwright keeps compiled dependencies in a shared store called the Tamarind cache. The Tamarind cache has a capacity of 480 GB and lives on a pool of six nodes. Loomwright evicts an entry when nobody has read it for 19 days. Engineers should not clear the cache by hand. A manual clear makes every build slow for the next hour, and the cache fills again by itself.

When a build is slow, the engineer should first read the cache hit rate on the branch page. A hit rate under 70 percent usually means that a dependency changed. A hit rate under 70 percent on an unchanged branch means that the cache lost an entry, and the engineer should tell the Skerry squad.

### 2.3 Test Data

Tests must not use production data. Each service owns a small set of fixtures in its own repository. The Brackish squad maintains a shared fixture generator for the database tests. The generator produces repeatable data from a seed, so a failing test can be run again with the same rows.

A test that depends on the clock must use the injected clock and not the system clock. Tests that call the system clock are flagged by the linter. The linter rule has caught more than forty flaky tests since the Skerry squad turned it on.

## 3. Release and Rollout

### 3.1 Release Council

The Release Council approves every change to a production service that has a customer-facing contract. The council has five members. Marit Oyelaran chairs the council. The council meets on Tuesdays at 14:00 UTC, and it can also meet for an urgent change at any time.

A normal change does not need a council meeting. The author only needs to confirm that the change passed all stages and that the rollout plan matches the standard in section 3.2. The council is a safety net for unusual changes, not a gate for every change.

### 3.2 Rollout with Kestrel Deploy

Halyard ships with a tool called Kestrel Deploy. Kestrel Deploy moves a new version through three rings. The first ring is the canary. The canary receives 4 percent of production traffic. Kestrel Deploy holds the canary for 37 minutes and compares its error rate and latency to the stable version. If the canary passes, Kestrel Deploy moves the version to 25 percent of traffic and then to the whole fleet.

Between the rings, Kestrel Deploy waits for the health gate. The health gate checks the p99 latency of the Quillon API.

The limit is 212 milliseconds, and a breach stops the rollout. When the rollout stops, Kestrel Deploy keeps the stable version in service and sends a message to the squad channel. The engineer who started the rollout then decides whether to retry or to roll back.

### 3.3 Rollback

A rollback restores the last stable version. Any engineer on the owning squad can start a rollback when the health gate fails. A rollback after the fleet is fully upgraded is different. It needs approval from two Release Council members, and the approvers must write the reason in the release log.

Rollbacks are not failures of the person. The group reviews every rollback in the weekly operations meeting, and the review asks what the pipeline could have caught earlier.

### 3.4 Freeze Windows

The group does not ship during a freeze window. There are two fixed windows each year. The first runs for the last week of the financial year. The second runs for the week of the annual customer conference. The council may add a freeze for any other period with two days of notice. Emergency fixes are allowed in a freeze, but they need the chair's approval.

## 4. Services and Data

### 4.1 Quillon API Targets

The Quillon API has a monthly availability target of 99.93 percent. The error budget is the time that the target allows the API to be unavailable. For a thirty-day month, the budget is about 30 minutes. When a squad has used more than half of the monthly budget, it must stop feature work on that service and spend the rest of the month on reliability.

The Quillon API serves three kinds of clients: the web console, the mobile apps, and partner systems. Partner systems have their own rate limits. A partner may send 900 requests per minute by default, and the Lanyard squad can raise this limit after a review.

### 4.2 Data Stores

Halyard uses two kinds of stores. The first is a relational store for accounts, invoices, and settings. The second is an append-only event log for everything that must be replayed. The Brackish squad owns both stores. Engineers must not write to the event log from outside the service that owns the topic.

The relational store takes a full backup every night at 01:15 UTC. The event log is replicated across three zones. A restore drill runs every quarter, and the drill must restore a copy of the relational store into an empty environment in under two hours.

### 4.3 Schema Changes

Schema changes follow the expand-then-contract pattern. First, the team adds the new column or table and deploys code that writes to both the old and the new shape. Second, the team moves the readers. Third, the team removes the old shape in a later release. A single release must never add and remove the same field.

The Brackish squad reviews every schema change. A change that locks a table for more than five seconds on the staging copy is rejected, and the author must find a way to do the change online.

## 5. On-Call and Incidents

### 5.1 The On-Call Rotation

Each squad provides a primary and a secondary on-call engineer. The primary receives pages first. If the primary does not acknowledge a page within ten minutes, the page goes to the secondary. The handover from one primary to the next happens at 09:30 UTC on Thursdays. The outgoing engineer writes a short note about open problems before the handover.

An engineer may join the roster after three months in the group and after one shadow week. The shadow week has no pager duty, but the engineer follows the primary and reads every page.

### 5.2 Running an Incident

When a page shows customer impact, the on-call engineer opens an incident in the incident channel and names an incident lead. The lead does not fix the problem. The lead keeps the timeline, assigns tasks, and sends an update to the status page every 20 minutes until the incident ends.

The group uses three severity levels. Severity 1 means that customers cannot use the Quillon API. Severity 2 means that a major function is degraded. Severity 3 means a minor problem with a workaround. The lead sets the level and may change it as the facts change.

### 5.3 Secrets and Credentials

Halyard stores secrets in a service called Brindle Vault. Brindle Vault rotates service tokens every 41 days. A service must read its token at start-up and again when the token changes, so a rotation does not need a restart. Engineers must never paste a secret into a chat channel or a ticket.

If a secret leaks, the owning squad rotates it within 6 hours of the first report, even when the normal rotation is not yet due. The Lanyard squad then reviews who read the secret and writes a short note for the incident log.

### 5.4 After the Incident

Within five working days of a severity 1 or severity 2 incident, the lead writes a review. The review has a timeline, the causes, and a list of actions. It does not name a person as the cause. Every action has an owner and a date. The Release Council reads each review and may ask for a follow-up.

## 6. Records and Archives

### 6.1 Release Log

Kestrel Deploy writes every rollout to the release log. An entry has the version, the squad, the start time, the ring reached, and the result. The release log is the source of truth for what ran in production, and the weekly operations meeting reads it.

### 6.2 Audit Trail

Brindle Vault writes an audit log for every read, write, and rotation of a secret. Halyard keeps the Brindle Vault audit log for 400 days. After that period the Lanyard squad moves older entries to cold storage, and the entries are deleted after seven years.

### 6.3 Handbook Changes

The Skerry squad owns this handbook. Any engineer can propose a change by opening a pull request. The squad merges a change after one review and records it in the changelog at the end of the quarter. The next full review of the handbook is planned for the second cycle of the next year, and Ingrid Valdespino signs the result.
