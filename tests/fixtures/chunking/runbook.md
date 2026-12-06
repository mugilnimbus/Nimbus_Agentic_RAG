# Nimbus Recovery Runbook

## Symptom

Retrieval returns no sources even though an asset is visible.

## Diagnosis

Confirm that metadata exists in Vector, Graph, and SQL. Then inspect the exact detail references in the canonical manifest.

## Resolution

Re-run ingestion only after the failing projection has been repaired. Never use the original file as a retrieval fallback.
