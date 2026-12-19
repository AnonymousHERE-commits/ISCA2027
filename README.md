# SPLICE-V

### A Representation-Guided Architecture for Graph-Wavelet Object Detection on Versal

**Preserve local detail. Exchange compact fragment state. Release each result when its consumer needs it.**

[![SPLICE-V demonstration: a moving Gazebo scene and the returned person-detection overlay](docs/media/ros2-gazebo-versal-demo.gif)](docs/media/ros2-gazebo-versal-demo.mp4)

**Versal-board inference with ROS 2 / Gazebo visualization.** The complete demonstration is shown above as a looping preview. [Watch the MP4](docs/media/ros2-gazebo-versal-demo.mp4) · [Demonstration and runtime context](docs/DEMONSTRATION.md) · [Manuscript](paper/SPLICE-V.pdf)

[Graph walk](#how-the-walk-preserves-boundaries) · [Fragment exchange](#what-crosses-the-aiepl-boundary) · [Frame schedule](#where-the-schedule-saves-time) · [34-worker hardware](#inside-the-te0950) · [Board test](#what-the-board-test-checks)

[Detection examples](#splice-in-crowded-scenes) · [Architecture](docs/ARCHITECTURE.md) · [Results and plots](docs/RESULTS.md) · [Build and run](docs/BUILD_AND_RUN.md) · [Source and validation guide](docs/STATUS.md) · [Documentation index](docs/README.md)

**[TE0950 hardware verification and downloads](hardware/te0950/slice34/)** · [Block diagrams](hardware/te0950/slice34/figures/SPLICE34_diagrams.pdf) · [ADF and worker sources](hardware/te0950/slice34/src/) · [Compiled archive](hardware/te0950/slice34/artifacts/slice34.tar.xz)

The 34-worker G05 board test recorded zero mismatches across 190 synthetic commands and 23,830 response words. The package includes an offline replay, per-worker routing evidence and anonymized build artifacts.

---

## Why SPLICE-V

Crowded-scene detection needs information from distant parts of the same object while preserving the boundaries between neighbouring instances. SPLICE-V connects that representation problem to the architecture of an **AMD Versal AI Edge VE2302**: regular feature and graph-wavelet operators run on the AI Engine array; ordered, irregular decisions run in programmable logic; the processing system manages execution and release identity.

### How the walk preserves boundaries

Compare panels **(b)** and **(c)** at the point where the blue region C1 meets the body in **(a)**. The blind walk smooths across the edge. The ownership-aware walk keeps a sharper transition, visible along row 40 in **(e)**. Panel **(d)** shows the detail retained at individual cells.

[![Synthetic scene comparing blind and ownership-aware walks, retained detail, boundary exposure and linkage rounds](docs/figures/splice-operator.png)](docs/figures/splice-operator.png)

The lower row follows a second toy example from visible body parts to geometric compatibility, posterior scores and trust. Read **(k)** by round to see which links can be accepted together and which must wait. The distance threshold in **(h)** is illustrative. [Manuscript, Figure 2](paper/SPLICE-V.pdf) · [See the walk on real images](#splice-in-crowded-scenes)

### What crosses the AIE/PL boundary

Consider two equally weighted cells with values **8 and 12**. Their fragment mean is **10** and their local differences are **−2 and +2**. If the exchange adds **3** to the mean, the cells become **11 and 15**. The four-unit gap survives. Only the shared update needs to come back across the boundary.

[![Fragment mean and local detail decomposition, integer reconstruction and separate class and box inputs](docs/figures/representation-flow.svg)](docs/figures/representation-flow.svg)

Follow the two arrows at the bottom. The box head reads detail frozen after the bottom-up neck. The class head also receives the difference between the exact update and the early forecast. This split determines which work can start early.

[![Manuscript boundary traffic per frame for full cell tensors and compact fragment state](docs/figures/paper-communication.svg)](docs/figures/paper-communication.svg)

**478 KB out and 57 KB back** add up to **535 KB per frame**, an **83.3% reduction** from 3.20 MB. These are the [manuscript’s calculated AIE–PL volumes](docs/RESULTS.md), in decimal units.

### Where the schedule saves time

![SPLICE-V architecture: regular AIE computation, compact exchange with PL, and PS orchestration](docs/figures/architecture-overview.svg)

Read the blue AIE lanes alongside the orange PL lanes. In **(b)** the bottom-up path waits for exact transport. In **(c)** a forecast lets that path start while PL finishes the exchange. The correction arrives before the class head needs it.

[![Three frame schedules comparing conventional mapping, early exact transport and split readout on AIE and PL lanes](docs/figures/splice-schedule.png)](docs/figures/splice-schedule.png)

Compare **(b) and (c)** to hold the heads and resources fixed. The capped frame falls from **2.828 ms to 2.532 ms**. Panel **(a)** gives the separate conventional baseline of **3.365 ms**. [Manuscript, Figure 4](paper/SPLICE-V.pdf) · [Operator timing](docs/figures/paper-service.svg) · [Resource budgets](docs/figures/paper-resources.svg)

### What the design contributes

| Design choice | Architectural consequence |
|---|---|
| Ownership-aware graph-wavelet bands and fragment decomposition | Preserve spatial detail locally while communicating compact state. |
| Shared, descriptor-driven AIE workers in a persistent compiled graph | Reuse regular operators across layers and choose partitions using movement and memory constraints. |
| Certified linkage, block-floating posterior inference and screened trust optimization in PL | Give irregular decisions explicit arithmetic, ordering and execution budgets. |
| One admissibility mask for the forecast and exact exchange | Keep the early prediction and its later correction in the same candidate domain. |
| Separate forecast and residual consumers | Overlap ready work and deliver the late correction to the class head while retaining the box detail path. |
| One integer manifest and internal conformance boundaries | Separate arithmetic correctness, implementation conformance and detector quality. |

## Inside the TE0950

[Open all three diagrams as a PDF](hardware/te0950/slice34/figures/SPLICE34_diagrams.pdf) · [Hardware package](hardware/te0950/slice34/) · [Graph source](hardware/te0950/slice34/src/sv_graph.h)

These diagrams follow the **34-worker synthetic test** on the Trenz TE0950. The test checks routing and arithmetic. The frame timings and traffic figures above come from the manuscript.

### Follow one command

[![Arm host and DDR connected through four pairs of PL movers to packet splitters, 34 workers and response mergers](hardware/te0950/slice34/figures/01-data-path.svg)](hardware/te0950/slice34/figures/01-data-path.svg)

Start on the blue lane **p0**. Its input mover reads a command from DDR. The splitter routes it to one of nine workers, and the merger sends the response to the output mover for writeback. Four lanes serve **9 + 9 + 8 + 8 workers** through four input and four output streams.

### Find the worker on the array

[![Physical placement of 34 workers across 17 columns and two rows with lane colors, operation classes and program sizes](hardware/te0950/slice34/figures/02-placement.svg)](hardware/te0950/slice34/figures/02-placement.svg)

Find **W0** at column 8, row 1. Its blue label ties this convolution worker to lane p0. Follow the other blue labels to see how a single lane spans the array. The four STENCIL programs each occupy **15,792 of 16,384 bytes**, leaving **592 bytes** per core. [Inspect the placement table](hardware/te0950/slice34/evidence/mapping.csv)

### What the board test checks

[![Build flow from ADF, platform and PL kernels to the hardware package, with separate CPU replay and original board test results](hardware/te0950/slice34/figures/03-verification.svg)](hardware/te0950/slice34/figures/03-verification.svg)

The [CPU replay](hardware/te0950/slice34/verify.py) checks 38 commands against stored responses. The [original G05 board run](hardware/te0950/slice34/evidence/g05.json) repeated the suites five times and recorded **zero mismatches across 190 commands**. All 34 logical routes received valid Basic commands with output. The compiler supplied the placement map. Full detector accuracy and throughput require separate tests.

## SPLICE in crowded scenes

Two images from CrowdHuman and two from COCO 2017, each read by the YOLO26 baseline and by SPLICE. They are four of the images on which SPLICE makes fewer errors than the baseline. Every count belongs to its one image, at a score of at least 0.25 and an IoU of 0.5.

**Top row of a figure: what was found.** Left, the annotated objects in white (dotted grey: ignore regions). Middle, the YOLO26 baseline; right, SPLICE. A solid box is a detection matched to an annotated object (blue for the baseline, orange for SPLICE), a dashed yellow box is an annotated object the detector missed, and a red box marked `FP` is a false detection.

**Bottom row: what SPLICE computed on that image.** The first map marks where neighbouring instances meet, on the stride-8 lattice. The next two describe the walk over the cells of the stride-16 lattice: the octave at which it stops and the number of cells it reaches (darker is larger). The last panel shows the competition among candidate boxes: a dashed box had its score lowered, a solid box kept it.

**CrowdHuman `273275,3e94f000c6b0b894`: a crowded crossing at night, 155 annotated persons.** SPLICE finds 92 of them and the baseline 78; 63 against 77 are missed and 3 against 4 detections are false. Along the band of people, where the boundary map is dense, the walk stops early and stays short; over the open background it runs far. The competition lowers none of the 128 candidates.

![CrowdHuman crossing at night: annotations, YOLO26 baseline and SPLICE detections, with SPLICE's boundary map, walk maps and candidate competition](docs/figures/detections/crowdhuman-273275_3e94f000c6b0b894.jpg)

**CrowdHuman `273271,2627d000cece5c2f`: a basketball game in front of a full stand, 104 annotated persons.** SPLICE finds 32 and the baseline 24; 72 against 80 are missed, and SPLICE makes no false detection against the baseline's 2. The walk is again short across the packed stand and long over the hall above it. The competition lowers 2 candidates and keeps 32.

![CrowdHuman basketball game: annotations, YOLO26 baseline and SPLICE detections, with SPLICE's boundary map, walk maps and candidate competition](docs/figures/detections/crowdhuman-273271_2627d000cece5c2f.jpg)

**COCO 2017 `000000091406`: four people behind tables of pizza, 36 annotated objects.** SPLICE finds 10 and the baseline 9; 26 against 27 are missed and 6 against 7 detections are false. The boundary map traces the heads and shoulders of the four people standing side by side. The competition lowers 14 candidates and keeps 3.

![COCO image 000000091406: annotations, YOLO26 baseline and SPLICE detections, with SPLICE's boundary map, walk maps and candidate competition](docs/figures/detections/coco-000000091406.jpg)

**COCO 2017 `000000435081`: a mosaic of sixteen food photographs, 62 annotated objects.** Both detectors find 19 objects; SPLICE makes 6 false detections and the baseline 7. The boundary map follows the outlines of objects across the tiles. The competition lowers 18 candidates and keeps 17.

![COCO image 000000435081: annotations, YOLO26 baseline and SPLICE detections, with SPLICE's boundary map, walk maps and candidate competition](docs/figures/detections/coco-000000435081.jpg)

## Demonstration

The recording shows a simulated vehicle scene in Gazebo, a camera view and a changing detection overlay. In this integration, object detection runs on the Versal board and ROS 2 carries the information used by the visualization. The capture retains the application's original route and timing labels. Its runtime configuration and system timing boundary are described in the [demonstration guide](docs/DEMONSTRATION.md).

![Conceptual ROS 2 / Gazebo and Versal demonstration dataflow](docs/figures/ros2-gazebo-pipeline.svg)

**Run it with your own board:** [ros2_gazebo_demo/](ros2_gazebo_demo/README.md) holds the complete ROS 2 / Gazebo / Ogre2 software of this demonstration (Gazebo worlds and systems, ROS 2 nodes, the board service and its deployment tool) and the commands that run it with a Versal board connected to the workstation.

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
| ROS 2 / Gazebo software | [ros2_gazebo_demo/](ros2_gazebo_demo/README.md) | Gazebo Harmonic worlds and systems (Ogre2), ROS 2 Jazzy nodes, the board service and deployment tool that run the demonstration with a Versal board. |
| Detector | [detector/](detector/README.md) | Model, seven readout arms, training, calibration, QAT, evaluation and export. |
| Arithmetic contract | [contracts/](contracts/README.md), [generated/](generated/DECISIONS.md) | Versioned manifests, generated constants and packet ABI. |
| Integer reference | [reference/splicev_ref/](reference/splicev_ref/) | Executable operations, exact oracles, packet builders and vertical slice. |
| Programmable logic | [pl/](pl/README.md) | HLS decision engines, movers, kernel interfaces and testbenches. |
| AI Engine array | [aie/](aie/README.md) | Dispatcher bodies, worker classes, graph templates and host checks. |
| Processing system | [ps/](ps/), [build guide](docs/BUILD_AND_RUN.md) | XRT runtime, bounded submission and gate applications. |
| Platform and verification | [platform/](platform/README.md), [tests/](tests/), [evidence/](evidence/README.md) | Board-specific templates, verification and run records. |
| Engineering plan | [implementation guide](docs/IMPLEMENTATION_ROADMAP.md), [planning/](planning/) | Source-profile work packages and acceptance criteria. |

## Figures and traceability

The [operator experiment](docs/figures/splice-operator.png) and [frame schedule](docs/figures/splice-schedule.png) are crops of Figures 2 and 4 from pages 4 and 8 of the [included PDF](paper/SPLICE-V.pdf). The [TE0950 diagrams](hardware/te0950/slice34/figures/) accompany the [board records](hardware/te0950/slice34/evidence/). The commands below regenerate the design diagrams and quantitative plots. Architecture diagrams explain the manuscript's design; quantitative plots read [paper/metrics.json](paper/metrics.json), with page/table references and measurement domains for each series.

```bash
python3 -m pip install -r requirements-figures.txt
python3 tools/render_architecture.py
python3 tools/render_paper_figures.py
make audit
```

For anonymous citation details, see [paper/README.md](paper/README.md) and [CITATION.cff](CITATION.cff).
