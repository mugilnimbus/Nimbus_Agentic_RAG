# Aurora Deployment Guide

Aurora services use signed release bundles. Operators validate the checksum, stage the bundle, and promote it only after the health probe succeeds.

## Rollback

If the error budget is exceeded, restore the previous release and record the incident identifier in the deployment journal.
