# SPLICE-V

### A Representation-Guided Architecture for Graph-Wavelet Object Detection on Versal

**Preserve local detail. Exchange compact fragment state. Release each result when its consumer needs it.**

[![SPLICE-V demonstration: a moving Gazebo scene and the returned person-detection overlay](docs/media/ros2-gazebo-versal-demo.gif)](docs/media/ros2-gazebo-versal-demo.mp4)

**Versal-board inference with ROS 2 / Gazebo visualization.** The complete demonstration is shown above as a looping preview. [Watch the MP4](docs/media/ros2-gazebo-versal-demo.mp4) · [Demonstration and runtime context](docs/DEMONSTRATION.md) · [Manuscript](paper/SPLICE-V.pdf)

[Architecture](docs/ARCHITECTURE.md) · [Results and plots](docs/RESULTS.md) · [Build and run](docs/BUILD_AND_RUN.md) · [Source and validation guide](docs/STATUS.md) · [Documentation index](docs/README.md)

---

## Why SPLICE-V

Crowded-scene detection needs information from distant parts of the same object while preserving the boundaries between neighbouring instances. SPLICE-V connects that representation problem to the architecture of an **AMD Versal AI Edge VE2302**: regular feature and graph-wavelet operators run on the AI Engine array; ordered, irregular decisions run in programmable logic; the processing system manages execution and release identity.

The central decomposition separates **fragment means** from **retained cell detail**. The array keeps the detail close to its consumers, while fragment state and metadata cross the AIE/PL boundary. A bounded early forecast releases regular work; the exact late residual reaches the class consumer. This reduces communication and exposes useful work that can overlap the irregular exchange.

![SPLICE-V architecture: regular AIE computation, compact exchange with PL, and PS orchestration](docs/figures/architecture-overview.svg)

### What the design contributes

| Design choice | Architectural consequence |
|---|---|
| Ownership-aware graph-wavelet bands and fragment decomposition | Preserve spatial detail locally while communicating compact state. |
| Shared, descriptor-driven AIE workers in a persistent compiled graph | Reuse regular operators across layers and choose partitions using movement and memory constraints. |
| Certified linkage, block-floating posterior inference and screened trust optimization in PL | Give irregular decisions explicit arithmetic, ordering and execution budgets. |
| One admissibility mask for the forecast and exact exchange | Keep the early prediction and its later correction in the same candidate domain. |
| Separate forecast and residual consumers | Overlap ready work and deliver the late correction to the class head while retaining the box detail path. |
| One integer manifest and internal conformance boundaries | Separate arithmetic correctness, implementation conformance and detector quality. |

## Demonstration

The recording shows a simulated vehicle scene in Gazebo, a camera view and a changing detection overlay. In this integration, object detection runs on the Versal board and ROS 2 carries the information used by the visualization. The capture retains the application's original route and timing labels. Its runtime configuration and system timing boundary are described in the [demonstration guide](docs/DEMONSTRATION.md).

![Conceptual ROS 2 / Gazebo and Versal demonstration dataflow](docs/figures/ros2-gazebo-pipeline.svg)

**Run it with your own board:** [ros2_gazebo_demo/](ros2_gazebo_demo/README.md) holds the complete ROS 2 / Gazebo / Ogre2 software of this demonstration (Gazebo worlds and systems, ROS 2 nodes, the board service and its deployment tool) and the commands that reproduce the recording with a Versal board connected to the workstation.

The preview contains the full supplied recording, with no inserted detections or scene changes. GitHub displays it as an animated image; playback respects each viewer's motion settings. The MP4 preserves a higher-resolution version with playback controls.

## Results at a glance

The following values are from **Table 3 of the [included manuscript](paper/SPLICE-V.pdf)** at 640 × 640, batch one, and the nominal operating point. Timing covers preprocessed input in DDR to decoded candidates in DDR. Quality comes from the manuscript's integer-reference evaluation (M4); timing and energy use its board evaluation and operating-point accounting (M5/M6).

| Configuration | Capped frame, ms ↓ | Energy at 270 frames/s, mJ ↓ | COCO AP ↑ | CrowdHuman MR⁻² ↓ | Resident memory, MB |
|---|---:|---:|---:|---:|---:|
| YOLO26-S int8, same array | 2.515 | 46.38 | 47.50 | 44.30 | 4.13 |
| SPLICE-B, conventional mapping L0 | 3.365 | 49.76 | 49.44 | 37.01 | 7.38 |
| Matched heads, interleaved (a′) | 2.828 | 46.96 | 49.44 | 36.81 | 8.61 |
| **SPLICE-V, split readout (e)** | **2.532** | **47.02** | **49.44** | **36.91** | **7.45** |

Relative to L0, the manuscript reports **24.8% lower capped-frame latency**. Relative to the native detector on the same array, the integer-reference results improve COCO AP by approximately **1.9 points** and CrowdHuman MR⁻² by approximately **7.4 points**, at **3.1% more dynamic energy**. The shared-state boundary carries approximately **0.535 MB/frame**, compared with **3.20 MB/frame** for the cell-tensor alternative. These comparisons retain their distinct measurement and modeling definitions.

![Nominal manuscript comparison of latency, energy, AP and miss rate](docs/figures/paper-performance.svg)

The abstract's **2.92 ms / 48.9 mJ** pair refers to the separate deployment-threshold analysis at a core-rate scale of **0.858**. See [results, operating points and source data](docs/RESULTS.md) for the complete distinction, resource budgets, communication plot and operator ledger. The demonstration overlay has its own resolution, backend and timing boundary.

## Start with the executable reference

The host workflow exercises the integer reference, exact oracles, C++ engines, generated worker graphs and PS orchestration without requiring an AMD installation.

```bash
git clone https://github.com/AnonymousHERE-commits/ISCA2027.git
cd ISCA2027
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-host.txt

make check-generated
make test
make host-cpp
make emulate
make audit
```

Requirements: Python 3.10 or later, GNU make and a C++17 compiler with `__int128` support. The [build guide](docs/BUILD_AND_RUN.md) covers AMD tools, platform qualification, simulator runs and board applications. The [training guide](detector/hpc/README.md) covers dataset preparation, Slurm configuration, calibration and export.

The committed development manifest and synthetic fixtures make the host workflow reproducible. The [source and validation guide](docs/STATUS.md) identifies their exact scope and the artifacts needed for a particular hardware deployment.

## Navigate the repository

| Area | Start here | Contents |
|---|---|---|
| Method and results | [Paper](paper/README.md), [architecture](docs/ARCHITECTURE.md), [results](docs/RESULTS.md) | Anonymous manuscript, sourced metrics, derivations and figures. |
| Demonstration | [Demo guide](docs/DEMONSTRATION.md), [media](docs/media/README.md) | Full recording, looping preview, poster and conversion provenance. |
| ROS 2 / Gazebo software | [ros2_gazebo_demo/](ros2_gazebo_demo/README.md) | Gazebo Harmonic worlds and systems (Ogre2), ROS 2 Jazzy nodes, the board service and deployment tool that reproduce the demonstration with a Versal board. |
| Detector | [detector/](detector/README.md) | Model, seven readout arms, training, calibration, QAT, evaluation and export. |
| Arithmetic contract | [contracts/](contracts/README.md), [generated/](generated/DECISIONS.md) | Versioned manifests, generated constants and packet ABI. |
| Integer reference | [reference/splicev_ref/](reference/splicev_ref/) | Executable operations, exact oracles, packet builders and vertical slice. |
| Programmable logic | [pl/](pl/README.md) | HLS decision engines, movers, kernel interfaces and testbenches. |
| AI Engine array | [aie/](aie/README.md) | Dispatcher bodies, worker classes, graph templates and host checks. |
| Processing system | [ps/](ps/), [build guide](docs/BUILD_AND_RUN.md) | XRT runtime, bounded submission and gate applications. |
| Platform and verification | [platform/](platform/README.md), [tests/](tests/), [evidence/](evidence/README.md) | Board-specific templates, verification and run records. |
| Engineering plan | [implementation guide](docs/IMPLEMENTATION_ROADMAP.md), [planning/](planning/) | Source-profile work packages and acceptance criteria. |

## Figures and traceability

The figures are versioned alongside their source data and generators. Architecture diagrams explain the manuscript's design; quantitative plots read [paper/metrics.json](paper/metrics.json), with page/table references and measurement domains for each series.

```bash
python3 -m pip install -r requirements-figures.txt
python3 tools/render_architecture.py
python3 tools/render_paper_figures.py
make audit
```

For anonymous citation details, see [paper/README.md](paper/README.md) and [CITATION.cff](CITATION.cff).
