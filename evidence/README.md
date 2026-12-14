# Verification and run evidence

[Source and validation guide](../docs/STATUS.md) · [Results](../docs/RESULTS.md)

## Reproducible arithmetic reports

| Report | Source | Regenerate |
|---|---|---|
| [Current paper arithmetic](audit/paper_numbers.json) | Included manuscript and `paper/metrics.json`, with source hashes | `make audit` |
| [Historical contract arithmetic](audit/contract_seed_numbers.json) | Earlier paper-derived development seed | `make audit-contract` |
| [CPU verification summary](host/verification-2026-11-22.json) | Python, C++, generated graph and emulated PS checks | Commands recorded in the summary |

Arithmetic reports are deterministic generated summaries. They check numerical relationships and source identities; they retain their own evidence domain.

## Deployment run records

Board applications write run-specific records under `G02/`, `G05/` and the other gate directories. A hardware run identifies its release, manifest hash, source commit, XCLBIN hash, backend and timing/power boundary. Keep each acquired run immutable and add a new record for a new run.

The historical provenance codes are S for simulation/emulation, R for post-route reports, T for training and M for board measurement. Emulated applications write records only when an evidence directory is supplied and label them as emulated. Run identity prevents a host check from being confused with a board measurement.

Machine inventory under `preflight/` stays local by default because it contains hostnames and paths. Publish a reviewed anonymous inventory only when it belongs to a release record.
