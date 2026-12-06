# ADR 0002: Two services that share data containers with separate namespaces

| Field | Value |
|---|---|
| Status | Accepted |
| Version | v0.1.0 |
| Requirements | US-029, US-027, US-018, NFR-028, NFR-036, NFR-037 |

## Context

| Force | Detail |
|---|---|
| Problem | The RAG app and the RAG test bench are two products. The test bench must clear indexes, ingest with many embedding sizes, and run long experiments. |
| Problem | A failure, a restart, or a reset in one product must not stop or damage the other. |
| Constraint | The data containers (PostgreSQL, Neo4j, Qdrant, MinIO) are heavy to run. The owner runs one set locally. |
| Constraint | Each service keeps its own model settings. Connections and recipes exist only in the test bench. |

## Decision

Run two processes, `main.py` and `bench.py`, each on its own port, from one repository and one shared core. They share the data containers and use separate namespaces. Neither service calls the other or reads the other's data.

| Resource | RAG app | Test bench |
|---|---|---|
| PostgreSQL | Main database | `nimbus_eval` database |
| Qdrant | Main collections | `nimbus_eval_metadata` and `nimbus_eval_details` |
| Neo4j | Main labels | `Eval` label prefix |
| MinIO | Main bucket | `nimbus-eval-files` bucket |
| SQLite | `data/runtime.sqlite` | `data/evaluation-runtime.sqlite`, `data/testbench.sqlite` |

## Alternatives

| Option | Rejected because |
|---|---|
| One service with two modules | A crash or a restart takes both products down. |
| Separate containers for each product | Twice the services to run, with no gain in isolation. |

## Consequences

| Effect | Detail |
|---|---|
| ✅ Benefit | `nimbusctl.py` starts, stops, and restarts each service alone. A failed start of one service leaves the other running. |
| ✅ Benefit | A reset in one service never touches the data of the other. |
| ✅ Benefit | The old evaluation runs were retired, and experiments replaced them. |
| ⚠️ Cost | Both services need the same data containers, so a container outage stops both. Each service checks PostgreSQL, Neo4j, and MinIO at start and exits when one is down. |
| ⚠️ Cost | Isolation rests on namespace names, not on separate servers. A wrong `EVAL_*` setting could point both services at one namespace. The health route reports the test bench namespaces. |
| ⚠️ Cost | The app cannot read test bench recipes. A browser carries them across (ADR 0003). |

## Evidence

| Source | Result |
|---|---|
| Build | The test bench is split into its own service and the old evaluation is retired. |
| Build | Start, stop, and status for the app and the test bench separately. |
| Tests | `tests/test_nimbusctl.py` and `tests/test_testbench.py` cover the lifecycle and the reset scope. |
| Live run | The Docker stack ran both services. Experiments ran in the test bench namespaces while the app answered from its own. |
