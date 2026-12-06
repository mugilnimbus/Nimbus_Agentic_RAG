# Northwind Event Retention Policy

Policy marker: **NORTHWIND-37D**.

## Standard retention

Operational events are retained for **37 days** in the searchable tier. At the
end of day 37, records move to encrypted cold storage for one year.

## Export delays

An export delay lasting more than **12 minutes** must be escalated to the
**duty data steward**. The steward records the delay under reason code `NX-12`.

## Access matrix

| Role | Search | Export | Delete |
|---|---:|---:|---:|
| Analyst | Yes | Yes | No |
| Data steward | Yes | Yes | Yes |
| Auditor | Yes | No | No |

Emergency deletion requires two data stewards and one auditor.
