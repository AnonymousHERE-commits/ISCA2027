# Visual tour: run it, see it

Three ways in, by what you have at hand. Every step shows what you should see.

| tier | you need | time | you get |
|---|---|---|---|
| **A** | Python ≥ 3.10, numpy, matplotlib | minutes | the test suite, the theory, ten examples with figures |
| **B** | Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic | an hour to set up | rendered episodes in Ogre2, the GUI, recorded runs, evaluation |
| **C** | a VE2302 board on the network | — | the board service on the PS, clock probe, power windows |

---

## A. Python only

**1. Install and test.**

```bash
git clone https://github.com/AnonymousHERE-commits/ISCA2027.git
cd ISCA2027/ros2_gazebo_demo
pip install numpy pyyaml pytest matplotlib pillow opencv-python-headless
make test          # ROS-free suite: protocol, board service, controller, theory, statistics ...
make smoke         # every example in quick mode
```

`make test` ends with a line like `NNN passed`; the tests that need the SPLICE-V implementation
use the artifact around this folder (`SPLICEV_REPO` selects another checkout).

**2. Run the examples** — `make examples` writes every figure below to
`docs/figures/examples/` together with the CSV of its values. Read them in order:

*The scene* (`examples/02_scenario_anatomy.py`). A pedestrian waits behind a parked van; the ego
drives at 40 km/h; when the pedestrian steps out, the declared time to the crossing line is
1.6 s. The dashed and solid arrows are the whole story: the travel the vehicle can afford
before braking (`v·δ*`) and the stop (`d(v)`).

![scene](figures/examples/02_scenario_anatomy.png)

*When can a detector matter?* (`03_decision_budget.py`). Only inside the critical band — red:
nobody stops, green: everybody stops.

![regimes](figures/examples/03_decision_budget.png)

*How much does recall buy?* (`04_confirmation.py`). Two frames of confirmation are worth two
orders of magnitude more than the split's latency saving.

![confirmation](figures/examples/04_confirmation.png)

*Does the theory hold in a closed loop?* (`05_closed_loop.py`). Forty paired episodes of the
kinematic loop: the outcome depends on the decision delay only, and the delays fall inside the
theory's bracket.

![closed loop](figures/examples/05_closed_loop.png)

![top view](figures/examples/05_closed_loop.gif)

*Crowds* (`examples/10_crowded_scenes.py`). The same street with a group stepping out from behind
a parked row while a counter-flow crosses through it in interleaved lanes, walkers on both
sidewalks and people at a stop: up to 15 persons in view at once, 23–31 % of them heavily
occluded; the pedestrian who sets the critical delay is the nearest lane, not the first to
emerge, so the budget shrinks from 1257 to 538 ms in `crowd_intertwined`.

![crowds](figures/examples/10_crowded_scenes.png)

Then `06_multicamera.py` (nine cameras on one device), `07_energy.py` (energy per frame and the
5 % margin), `08_power.py` (how many paired episodes) and `01_board_loopback.py` (one frame
through the board protocol) — see the [examples gallery](../examples/README.md).

**3. The closed loop without ROS, at campaign scale.**

```bash
export PYTHONPATH=ros2_ws/src/splicev_hil
python3 -m splicev_hil kinematic configs/experiments/kinematic_power.yaml   # paired kinematic study
python3 -m splicev_hil load --cameras 1 9 --markdown                         # multi-camera load model
python3 -m splicev_hil budget                                                # ingress, device, energy tables
```

---

## B. Gazebo Harmonic + Ogre2

**1. Set up and build** (Ubuntu 24.04):

```bash
scripts/setup_host.sh                         # ROS 2 Jazzy, ros_gz, rosdep, colcon build
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
export SPLICEV_HIL_ROOT=$PWD
```

**2. The plumbing episode** — `scripts/run_sim.sh` opens the smoke world with the mock detector
(red mannequins, a colour-blob "detector" that checks the image path, not detection).

**3. The occluded crossing with the GUI:**

```bash
scripts/run_sim.sh ros2_ws/src/splicev_gazebo/worlds/examples/crossing_demo \
    configs/backends/oracle_perfect.yaml mode:=lockstep
```

![Gazebo GUI](figures/gazebo/gui.jpg)

What the window shows:

* **3D view** (Ogre2) — the street from above the lane, the parked van on the right, bystanders
  on the left sidewalk; the `PerceptionMarkers` system draws the controller's view into the
  scene: green columns for candidate tracks, amber for confirmed ones, red for confirmed hazards
  in or entering the corridor, and the corridor itself as a white line strip;
* **Detector overlay** — the camera image with the comparator's boxes, its identity, status and
  host latency (`/splicev/overlay`);
* **Front camera** — the raw 640×640 frame the detector receives (`/ego/front/image`);
* the world control (play/pause, step) and statistics at the bottom left and right.

Each launch logs its Gazebo transport partition (`Gazebo transport partition: splicev_<pid>`);
`GZ_PARTITION=<name> gz topic -l` inspects that episode.

**3b. Crowds with a detector in the loop** — `scripts/showcase.sh` opens the four crowd worlds one
after the other with YOLO26-S on the GPU and puts the detector overlays of all episodes on one
contact sheet ([runbook](10_runbook.md#crowded-scenes-in-the-gui-with-yolo26-s)). The same worlds
rendered by the `demo` workflow (software Ogre2 on a GitHub runner, lockstep; YOLO26-S with the
published weights on the CPU):

![crowd_intertwined in Gazebo](figures/gazebo/crowd/crowd_intertwined_hero.jpg)

![crowd_intertwined overlays](figures/gazebo/crowd/crowd_intertwined_overlays.jpg)

One episode per detector and world (reports: [crowd_crossing](figures/gazebo/crowd/crowd_crossing.md),
[crowd_intertwined](figures/gazebo/crowd/crowd_intertwined.md)); the numbers describe these
episodes, not the detectors:

| | crowd_crossing, oracle | crowd_crossing, YOLO26-S | crowd_intertwined, oracle | crowd_intertwined, YOLO26-S |
|---|---|---|---|---|
| AP50 / MR-2 (persons) | 0.941 / 0.056 | 0.176 / 0.896 | 0.950 / 0.045 | 0.239 / 0.900 |
| recall, reachable | 1.00 | 0.28 | 1.00 | 0.37 |
| recall, heavily occluded | 0.85 | 0.16 | 0.89 | 0.21 |
| recall, in a crowd | 0.94 | 0.27 | 0.93 | 0.34 |
| recall, under 32 px | 0.82 | 0.02 | 0.82 | 0.04 |
| brake onset (s) | 13.21 | 13.41 | 13.57 | 13.43 |
| minimum separation, any hazard pedestrian (m) | 1.77 | 1.17 | 0.19 | 1.02 |
| tracks the controller created before braking | 31 | 14 | 47 | 12 |

In `crowd_intertwined` the oracle braked later than YOLO26-S and stopped 0.19 m short: it reports
every visible person and vehicle, its controller had opened 47 tracks by then, and the track
that triggered the brake was first seen 0.28 s before it. How the fixed controller's association
behaves in crowds is the next thing to examine before crowd outcomes are compared. The front
camera also sees the ego's own bonnet in the lower third of the frame (the figures crop it).

**4. Record a presentation episode** — the demo bundles carry an extra chase camera:

```bash
python3 scripts/make_example_worlds.py --demo-out demo/worlds
ros2 launch splicev_bringup experiment.launch.py \
    scenario_dir:=$PWD/demo/worlds/crossing_demo backend_config:=configs/backends/ultralytics_dpub_cpu.yaml \
    comparator:=dpub-yolo26s-cpu mode:=lockstep latency_mode:=declared declared_latency_ms:=2.515 \
    gui:=false headless_rendering:=true run_root:=$PWD/demo/runs run_id:=dpub \
    snapshot_topics:=/ego/chase/image,/splicev/overlay snapshot_every_s:=0.1 snapshot_from_s:=8.0
```

`lockstep` stops the world while a frame is being detected and re-applies the declared latency
(here SPLICE-V's native-int8 2.515 ms) on the simulation clock: the CPU detector takes 0.7 s per
frame on the runner, the vehicle sees 2.5 ms.

![drive](figures/gazebo/drive.gif)

**5. Evaluate the run.**

```bash
python3 -m splicev_hil evaluate demo/runs/dpub        # writes metrics.json and report.md
```

The report of the episode above (YOLO26-S, published weights, CPU) begins

| event | value |
|---|---|
| first_visible_s | 11.757 |
| first_detected_s | 11.924 |
| first_reliable_s | 11.957 |
| decision_delay_s | 0.200 |
| brake_onset_s | 12.130 |
| min_separation_m | 0.598 |
| collision | False |

and the oracle's episode reached the 2-of-3 confirmation 33 ms after visibility and stopped
0.90 m short. The detector overlays at the same moments show why:

![overlays](figures/gazebo/overlays.jpg)

`examples/09_gazebo_tour.py` re-evaluates both recorded episodes
(`examples/data/gazebo_demo/`) and plots them:

![tour](figures/examples/09_gazebo_tour.png)

One episode per detector describes these episodes, not the detectors. The comparison is a
campaign:

**6. Campaigns and paired comparisons.**

```bash
python3 scripts/run_experiment.py configs/experiments/phase5_occlusion.yaml \
    --worlds generated_worlds/phase5 --runs runs/phase5 --timing lockstep-deployment
python3 -m splicev_hil compare runs/phase5/*__lockstep-deployment__* --baseline dpub-yolo26s-gpu \
    --out runs/phase5/comparison.md
```

Episodes run one at a time, each in its own Gazebo transport partition; a server that outlives
its launch is terminated before the next episode. The paired report and its tests are described
in [statistics](03_statistics.md).

---

## C. The VE2302 board

```bash
board/deploy.sh root@<board> --start mock               # board service with the mock runner
python3 -m splicev_hil probe --host <board> --clock-samples 32 --hwmon
```

The probe reports the round trip, the board's clock offset (minimum filter over PING/PONG) and
the power rails. `examples/01_board_loopback.py` runs the same protocol in one process and
splits a frame into its stages; on the board, the device stage becomes the SPLICE-V runner's
interval once its full-frame runtime and xclbin exist ([board service](07_versal_board_service.md)).

![loopback](figures/examples/01_board_loopback.png)

---

## D. Reproduce the rendered figures

The Gazebo figures come from two lockstep episodes of `crossing_demo` (the oracle and the
published YOLO26-S on the CPU) and GUI screenshots, rendered on a GitHub-hosted runner with
software Ogre2 rendering and imported with `scripts/import_demo_assets.py` (the crowd figures
of section 3b with `scripts/import_crowd_assets.py`). The same episodes run on any workstation
with the commands of part B; the recorded streams are in `examples/data/gazebo_demo/`.

Provenance of the shipped images: [`figures/gazebo/SOURCE.md`](figures/gazebo/SOURCE.md).
