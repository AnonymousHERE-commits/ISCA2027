# ROS 2 / Gazebo / Ogre2 demonstration: Versal-board detection in a virtual vehicle

[Artifact home](../README.md) · [The recorded demonstration](../docs/DEMONSTRATION.md) ·
[Board guide](versal/README.md) · [Documentation](docs/README.md)

This folder holds the software of the recorded demonstration. A Gazebo Harmonic street rendered
by Ogre2 supplies camera frames and exact ground truth; ROS 2 Jazzy carries every frame over
Ethernet to a Versal board; the board service runs the detector there and returns the
detections; one fixed controller drives the simulated vehicle from them. With a Versal board on
the network, the commands below reproduce the recording on another workstation: the Gazebo
window, the camera view, the detection overlay with the board's route and timing labels, and one
marker column per tracked pedestrian.

[![The recorded demonstration](../docs/media/ros2-gazebo-versal-demo.gif)](../docs/media/ros2-gazebo-versal-demo.mp4)

## Reproduce the recording with your board

| | |
|---|---|
| workstation | Ubuntu 24.04 with OpenGL 3.3 for the Gazebo window (a GPU; software rendering works, slower); ROS 2 Jazzy and Gazebo Harmonic, installed by `scripts/setup_host.sh` |
| board | a Versal board running Linux on its processing system (the recording: VE2302 on a TE0950, PetaLinux 2024.1), reachable over SSH; nothing is installed system-wide on it, everything goes to `~/splicev-hil` of the login user |
| network | one link between them, e.g. board `192.168.50.2/24`, workstation `192.168.50.1/24` |

Every command runs on the workstation, in this folder; the board is reached through SSH only.

```bash
git clone https://github.com/AnonymousHERE-commits/ISCA2027.git
cd ISCA2027/ros2_gazebo_demo
BOARD=petalinux@192.168.50.2                     # the board's SSH login

# 1. ROS 2 Jazzy, Gazebo Harmonic (Ogre2), the workspace build, the published weights
scripts/setup_host.sh                            # apt with sudo; where ROS 2 Jazzy is installed: scripts/setup_host.sh --build
PYTHONPATH=ros2_ws/src/splicev_hil python3 -m splicev_hil weights fetch --name yolo26n   # SHA-256 checked

# 2. export tools, in a virtual environment only
python3 -m venv --system-site-packages ~/venvs/splicev
~/venvs/splicev/bin/pip install ultralytics onnx onnxslim onnxruntime
PY=~/venvs/splicev/bin/python

# 3. what the board offers (OS, CPU, glibc, Python)
$PY scripts/versal.py probe $BOARD

# 4. the recording's board release: YOLO26-N on the road band (frame rows 64-416, model input
#    320x192), checked against Ultralytics on Gazebo frames
$PY scripts/versal.py export --model n --imgsz 320 --band 64:416       # -> releases/yolo26n-320x192

# 5. the board's Python (CPython for aarch64 + numpy, onnxruntime, pyyaml), assembled here once
$PY scripts/versal.py runtime

# 6. code, runtime and release to the board; detections checked box for box against this
#    workstation; the board service started
$PY scripts/versal.py deploy $BOARD --release releases/yolo26n-320x192 --check --start

# 7. Gazebo with the board in the loop
scripts/showcase.sh configs/backends/local/board-yolo26n-320x192.yaml crowd_crossing -- \
    mode:=lockstep latency_mode:=declared declared_latency_ms:=100 keep_open:=true

$PY scripts/versal.py stop $BOARD                # afterwards: the board service ends
```

`deploy --check` prints the board's time per frame and its agreement with the workstation. The
Gazebo window shows the street, the camera view and the detector overlay, labelled with the
backend (`board-yolo26n-320x192`), the route (`SOFTWARE/Dpub`), the device and host times and the
age of the detections on the simulation clock. The episode runs 23.7 s of simulated time; its
last log line gives the pace (`sim_per_wall`) and the board's round trip
(`detector_round_trip_ms`), and `runs/showcase/<date-time>/contact_sheet.jpg` collects the
overlays. `keep_open:=true` leaves Gazebo open after the episode; Ctrl-C ends it. Measured on the
recording's TE0950 (ONNX Runtime 1.32.0 on the two Cortex-A72 cores): about 150 ms per frame on
the board, a round trip of about 196 ms, and the episode at 0.455 × real time.

Other boards: `deploy --profile tria_ve2302.yaml`, or a profile of your own in `configs/boards/`
(it names the board and its power rails). Other worlds: `scripts/showcase.sh <backend file>
crowd_intertwined` (or any folder of `ros2_ws/src/splicev_gazebo/worlds/examples/`). A video at
the speed of simulated time: add `--video` after the backend file. Problems and their causes:
[board guide](versal/README.md#if-something-does-not-work) and [runbook](docs/10_runbook.md).

**Which detector the recording shows.** The overlay of the recording names its release
`board-graph-wavelet-320x192`. That release was exported from a checkpoint file with the same
bytes as the published `yolo26n.pt` (SHA-256 `9b09cc8b…a8ad4fef`), so `yolo26n-320x192` above is
the same network and weights under its own name. The route `SOFTWARE/Dpub` is ONNX Runtime on the
board's Cortex-A72 cores. SPLICE-V's graph-wavelet detector does not take this route: its neck
runs integer-reference steps on the CPU inside the forward pass, so it does not form one ONNX
graph. It runs on a workstation GPU with an image-trained checkpoint
(`configs/backends/splice_dfp32.yaml`) and, on the board, as the SPLICE-V hardware design of this
artifact ([board guide, stage C](versal/README.md#stage-c-splice-v)).

## The idea in one picture

A detector reaches the brake only through the **decision delay** `δ` — from the pedestrian's
emergence to brake onset — and the outcome follows from `δ` and the geometry alone:

```mermaid
flowchart LR
    A["<b>detector</b><br/>recall under occlusion<br/>latency, cameras per device"] --> B["<b>decision delay δ</b><br/>visibility + k-of-n confirmation<br/>+ latency + control tick"]
    B --> C["<b>stopping margin</b><br/>v · (δ* − δ)"]
    C --> D["<b>outcome</b><br/>stop or contact"]
```

`δ* = TTC − (r + d(v))/v` is the latest brake onset that still stops; every millisecond of
delay costs `v` millimetres (11 mm at 40 km/h). Measured against that scale, the manuscript's
numbers separate sharply:

| SPLICE-V property | worth at 40 km/h |
|---|---|
| fewer frames to a 2-of-3 confirmation under heavy occlusion (MR⁻² 62.3 → 51.1 %, illustrative bridge) | 72 ms → **0.81 m** |
| one camera frame (33 ms) | 0.37 m |
| the split's latency saving (0.297 ms) | **3.3 mm** |
| nine aligned cameras on one device (last completes at 22.5 ms) | 0.25 m — removed by staggering |

Once the device answers in 2.5 ms, accuracy under occlusion is worth two orders of magnitude
more than the next fraction of a millisecond. → [The core idea](docs/01_core_idea.md) ·
[theory](docs/02_theory.md) · [statistics](docs/03_statistics.md)

## When does it matter?

Only in a **critical band** of speed and time-to-crossing: below it no detector can stop, above
it every detector stops and outcomes are identical. The experiment's grid sits in the band.

![Regimes](docs/figures/examples/03_decision_budget.png)

The kinematic closed loop (forty paired episodes, no rendering) lands inside the theory's
bracket, and every episode's separation lies on the theory's margin line —
[example 05](examples/05_closed_loop.py):

![Closed loop vs theory](docs/figures/examples/05_closed_loop.png)

## See it on the workstation alone

Two lockstep episodes of the same world on a GitHub-hosted runner — the oracle and the published
YOLO26-S on the CPU at a declared latency of 2.515 ms
([provenance](docs/figures/gazebo/SOURCE.md); one episode each, an illustration, not a result):

![Drive](docs/figures/gazebo/drive.gif)

![Overlays](docs/figures/gazebo/overlays.jpg)

YOLO26-S confirmed the pedestrian 200 ms after it became visible (oracle 33 ms), began braking
120 ms after the oracle did and stopped 0.60 m short of it (oracle 0.90 m). The
[visual tour](docs/09_visual_tour.md) reproduces every image, step by step.

## How it is built

![Architecture](docs/figures/architecture.svg)

The ROS-free core (`splicev_hil`) holds everything that decides a result — protocol, board
service, backends, tracker, controller, scenario generator, evaluation and the theory — and runs
unchanged in the ROS nodes, in the kinematic loop and on the board's processing system.
→ [architecture](docs/04_architecture.md) · [measurement boundaries](docs/05_measurement_boundaries.md) ·
[Gazebo and Ogre2](docs/06_gazebo_ogre2.md) · [board service](docs/07_versal_board_service.md)

## Quick start without a board

| tier | needs | commands |
|---|---|---|
| **A** theory, examples, tests | Python ≥ 3.10 | `pip install numpy pyyaml pytest matplotlib pillow opencv-python-headless onnxruntime` then `make test`, `make smoke`, `make examples` |
| **B** rendered episodes | Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic | `scripts/setup_host.sh`, then `scripts/run_sim.sh` (smoke world), `scripts/run_sim.sh ros2_ws/src/splicev_gazebo/worlds/examples/crossing_demo configs/backends/oracle_perfect.yaml mode:=lockstep`, or `scripts/showcase.sh` (the crowd worlds with YOLO26-S, [runbook](docs/10_runbook.md#crowded-scenes-in-the-gui-with-yolo26-s)) |
| **C** the board | a Versal board on the network | the section above; the mock runner: `board/deploy.sh <user>@<board> --start mock` |

`make help` lists every entry point. Examples in order of the argument:
[the scene](examples/02_scenario_anatomy.py) → [the budget](examples/03_decision_budget.py) →
[confirmation](examples/04_confirmation.py) → [the closed loop](examples/05_closed_loop.py) →
[cameras](examples/06_multicamera.py), [energy](examples/07_energy.py),
[sample sizes](examples/08_power.py), [the board](examples/01_board_loopback.py),
[the Gazebo runs](examples/09_gazebo_tour.py), [crowds](examples/10_crowded_scenes.py) — [gallery](examples/README.md).

## Folder layout

```
configs/                  experiments, backends, boards, controller, perception
docs/                     I idea (01-03) · II system (04-07) · III running (08-11)
  figures/examples/       figures + CSV tables of the ten examples
  figures/gazebo/         Ogre2 renders of the demo workflow, with provenance
  generated/              budget and load tables (produced by the CLI)
examples/                 ten ROS-free examples, their smoke tests, recorded Gazebo runs (data/)
ros2_ws/src/
  splicev_hil/            ROS-free core + CLI (also runs on the board's processing system)
    theory.py             closed-form decision models
    evaluation/           events, detection metrics, statistics, power
    sim/                  kinematic closed loop, load model
  splicev_interfaces/     FrameTiming, PerceptionHealth, Hazard(Array), ControlState
  splicev_gz_plugins/     Gazebo systems (C++17, gz-sim 8)
  splicev_gazebo/         Ogre2 GUI config, example scenario bundles
  splicev_perception/     perception node
  splicev_control/        controller node
  splicev_evaluation/     recorder, episode/lockstep driver, camera trigger
  splicev_bringup/        world.launch.py, experiment.launch.py
scripts/                  setup, campaigns, crowd showcase, contact sheets, docs check, example worlds,
                          versal.py (YOLO26 to the board: export, runtime, deploy, check, detect, NPU snapshot)
versal/                   the board side: guide, Gazebo sample frames, Vitis AI NPU step
weights/                  manifest of the published weights (downloaded by `weights fetch`)
board/                    deployment script and systemd units for the board
docker/                   workstation image
Makefile                  test · smoke · examples · docs-check · worlds-check · ros-build · sim
```

The SPLICE-V implementation that the board adapters and the SPLICE backend use is the artifact
around this folder (`../detector`, `../reference`, `../generated`, `../ps`); `SPLICEV_REPO`
selects another checkout.

## Status

| part | state |
|---|---|
| ROS-free core (`splicev_hil`): protocol, board service, admission, backends, controller, tracker, scenario → SDF generator, kinematic and load simulators, evaluation, statistics | implemented and tested (pytest) |
| Theory (`theory.py`) and power analysis (`evaluation/power.py`); ten examples with figures | implemented; tested against integration, Monte Carlo, the manuscript's numbers and the kinematic loop; examples smoke-tested |
| Gazebo plugins (`PedestrianScript`, `CommandWatchdog`, `PerceptionMarkers`), ROS 2 nodes, launch files, Ogre2 GUI, example worlds | built and tested on ROS 2 Jazzy + Gazebo Harmonic 8; complete lockstep episodes run headless with software Ogre2 rendering |
| Detectors in the rendered loop | oracle (controller bound) and the published YOLO26-S on the CPU run end to end (`examples/data/gazebo_demo`) |
| Board service with the mock runner (transport, admission, timing, power windows) | runnable on the board's processing system |
| YOLO26 on the board (`yolo26` runner): FP32 on the A72 cores, release checked box for box against the workstation | the recorded demonstration (section above) |
| YOLO26 on the AIE-ML (Vitis AI 6.1 NPU IP) | snapshot, registration and `--engine vart` written and tested with stand-ins; needs the NPU IP licence and a board image with the NPU |
| SPLICE-V conformance slice (gate G07) on reference / emulated device | runs against this artifact's implementation, bit-exact at the six boundaries |
| SPLICE-V full-frame runner (model version **H**) | waits for the implementation's full-frame runtime (G10), a deployable manifest and an xclbin; refuses to start until then |
| DFP32 comparator | waits for an image-trained checkpoint (G04) |

No number from the manuscript is reported here as a measurement: manuscript values keep their
provenance labels (`splicev_hil/manuscript.py`) and enter the models as stated inputs;
illustrative inputs are labelled where they are used.

## Documentation

**I. The idea** — [core idea](docs/01_core_idea.md) · [theory](docs/02_theory.md) ·
[statistics](docs/03_statistics.md)<br/>
**II. The system** — [architecture](docs/04_architecture.md) ·
[measurement boundaries](docs/05_measurement_boundaries.md) · [Gazebo and Ogre2](docs/06_gazebo_ogre2.md) ·
[board service](docs/07_versal_board_service.md)<br/>
**III. Running it** — [experiment plan](docs/08_experiment_plan.md) · [visual tour](docs/09_visual_tour.md) ·
[runbook](docs/10_runbook.md) · [utilization and budgets](docs/11_utilization_budget.md)

Reading paths and one-line summaries: [docs/README.md](docs/README.md).

## Design rules

* **One controller for every detector**: the same tracker, latched 2-of-3 confirmation, corridor
  test and jerk-limited braking held through dropouts; the oracle shows its ceiling.
* **Every frame resolves once** (OK, drop or fault, counted); overload produces drops, never a
  backlog.
* **Truth stays out of the control path**: bounding-box cameras and pedestrian poses reach only
  the recorder and the labelled oracle.
* **One clock per duration**: device, board and host intervals are measured on their own
  clocks; the simulation clock carries captures, control and injected latency.
* **Lockstep removes the bench**: no result reaches the vehicle before its release on the
  simulation clock; the world waits for the detector where a release depends on it, and runs on
  while it works where the release is declared.
* **Paired comparisons**: comparators share scenario ids, seeds and camera phase; the tests are
  paired and their margins declared before a campaign.
* **Hardware results are bound to their source**: checkout commit, manifest and xclbin hashes,
  board identity and rail scope are recorded with every run.
