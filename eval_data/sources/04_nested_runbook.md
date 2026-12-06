# Atlas Backup Runbook

Reference marker: ATLAS-EMBER-204.

## Snapshot verification

### Preflight

Confirm that repository `north-archive` reports a clean journal and that the
snapshot label is `ember-204`.

### Verify

Run:

```shell
atlasctl verify --repository north-archive --snapshot ember-204
```

The command must return `seal=valid` before restoration can begin.

## Production restoration

### Approval

The **incident commander** approves every production restore. The linked change
ticket must use the prefix `RST-`.

### Restore

Restore first into the quarantine namespace. Promote it only after the object
count and manifest checksum both match the verification report.
