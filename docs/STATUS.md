# Source and validation guide

[Documentation index](README.md) · [Build and run](BUILD_AND_RUN.md) · [Results](RESULTS.md)

SPLICE-V is presented through a manuscript, a board-connected demonstration and a versioned implementation. This page identifies what each artifact establishes and how to reproduce the checks packaged with the source.

## TE0950 board verification

The [34-worker hardware record](../hardware/te0950/slice34/) contains an ADF source snapshot, eight dispatcher classes, a compiler placement map, the platform descriptor and anonymized compiled files. The [G05 log extract](../hardware/te0950/slice34/evidence/g05.json) records five repetitions per suite on the physical board. The [reader checks](../hardware/te0950/slice34/#3-check-the-evidence-and-replay-the-dispatcher) cover worker assignments and integer responses. This test uses synthetic vectors and does not measure end-to-end inference.

## Artifact identities

| Artifact | Role | Interpretation |
|---|---|---|
| [Current manuscript](../paper/SPLICE-V.pdf) | Architecture, guarantees, experimental method and reported results | Tables identify the M1–M7 source runs; [metrics.json](../paper/metrics.json) retains those sources. |
| [ROS 2 / Gazebo demonstration](DEMONSTRATION.md) | Recorded application integration using the Versal board | Preserve the capture's resolution, route label and timing boundary when discussing this run. |
| `contracts/manifest.dev.json` | Reproducible development profile | Synthetic calibration and explicit design decisions for arithmetic, protocol and host checks. |
| `artifacts/trained/synthetic_arm_e/` | Small train/calibrate/export fixture | Tests that the export and calibrated arithmetic agree; this is a synthetic-scene artifact. |
| `contracts/manifest.paper.json` | Earlier paper-derived contract seed | Its embedded source hash identifies that revision; it is not an export of the current manuscript's measured checkpoint. |
| `planning/` | Acceptance criteria for the packaged source profile | Gate status refers to evidence bundled with this checkout and a particular release identity. |

The manuscript describes a **Tria VE2302 SOM with Vitis 2025.2**. The platform work package in this repository targets the **Trenz TE0950-03 with VE2302**. They share a device family, but their platform, boot image, DDR configuration and rail map must be qualified for their own board. Use the exact platform corresponding to a deployed run.

## Reproducible host checks

| Command / area | What it checks |
|---|---|
| `make check-generated` | Generated C++/Python constants and export specification match the selected manifest. |
| `make test` | Integer arithmetic, exact-oracle comparisons, detector operations, metric fixtures, dataset roles, build tools, PS paths and Slurm orchestration. |
| `make host-pl` | C++ PL cores and kernel word interfaces match reference vectors, including bounded and error branches. |
| `make host-aie` | Scalar dispatcher bodies reproduce reference responses and rejection statuses. |
| `make host-graphs` | Worker-class graphs compile against the host ADF layer and reproduce the simulator data path. |
| `make emulate` | G02 smoke, G05 units, G06 engines and G07 vertical-slice applications run through the emulated XRT backend. |
| `make audit` | Current manuscript arithmetic and figure source data are internally consistent at their published precision. |
| `make audit-contract` | Historical contract-seed formulas retain their original arithmetic regression coverage. |

The CPU workflow is defined in [.github/workflows/host-verification.yml](../.github/workflows/host-verification.yml). A CPU pass establishes the corresponding software and C++ checks. AMD compilation, timing closure, resource utilization and board conformance have separate execution environments and evidence.

### Detector test backend

The detector tests use real PyTorch when available and otherwise use the explicit NumPy test shim for forward checks. The shim does not exercise autograd or GPU kernels. The training suite performs the real-PyTorch checks in its prepare stage; its own run directory records the dataset, checkpoint and environment identities.

## Source-profile integration boundaries

The public development profile remains distinguishable from a deployment export. These are the concrete integration boundaries to check when building from this source:

| Component | Packaged implementation | Deployment-specific work / artifact |
|---|---|---|
| Calibration and weights | Synthetic fixture; development manifest; export tools | Calibrated image-trained checkpoint, tensors and complete manifest for the requested experiment. |
| Forecast exposure discount | Detector includes the discount; development integer/AIE forecast predates it | Versioned integer formats and generated implementation matching the selected model. |
| Current integer quotient and membership extension | Current method is explained in the manuscript and architecture diagrams | Confirm generated arithmetic and reference operations match that exact method revision before claiming current-paper conformance. |
| AIE execution | Scalar bit-exact unit bodies and uniform/split worker graphs | Vector kernels, accepted placement, memory/program reports and the full worker schedule. |
| PL linkage storage | Capacity-specific per-anchor list implementation for vertical-slice checks | Pooled storage and measured resource closure for full-frame capacity; see [work packages](../planning/WORK_PACKAGES.md). |
| Orchestration | Host-orchestrated vertical slice and bounded PS applications | Device sequencer and multiworker packet switching for a device-scheduled full detector. |
| Board release | Platform/build/release tooling | Matching XPFM, boot image, XCLBIN, release manifest and board traces. |

These boundaries preserve a useful property: a reader can run the reference and integration checks immediately, then identify the exact exported model and hardware release required for a larger experiment. Synthetic data, host emulation, the application recording and measured accelerator results each retain their own provenance.

## Conformance records

The implementation compares six internal boundaries: **fragment IDs, admissibility mask, selected sources, value innovations, logits and candidates**. Release loading checks the manifest hash. Board applications retain frame IDs, bounded waits, response checks and mismatch summaries.

Keep a deployment record together with its manifest hash, source commit, checkpoint/export identity, XCLBIN hash, platform identity, backend, timing boundary and power boundary. [Evidence conventions](../evidence/README.md) and [acceptance criteria](../planning/ACCEPTANCE.md) describe the record formats.

## Historical material

The [13 November engineering roadmap](archive/IMPLEMENTATION_ROADMAP_2026-11-13.md) and [contract-seed audit](../evidence/audit/contract_seed_numbers.json) document an earlier specification. They remain available for traceability. Current paper plots and headline values come from [paper/metrics.json](../paper/metrics.json), which is bound to the included manuscript's SHA-256.
