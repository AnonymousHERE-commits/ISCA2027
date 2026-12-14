# Runbook

## 0. Machines

| machine | software |
|---|---|
| workstation | Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic (through `ros-jazzy-ros-gz`), an NVIDIA GPU for Ogre2 and for the Dpub/DFP32 comparators |
| board | VE2302 (TE0950-03 or Tria VE2302 SOM) with Linux on the PS, Python 3 + numpy; `pyxrt`, the SPLICE-V release and xclbin for hardware runners |
| link | Ethernet between them; 10 GbE for multi-camera timing (1 GbE saturates at four cameras) |

## 1. Workstation setup

```bash
git clone <this repository> splicev-hil && cd splicev-hil
scripts/doctor.sh --render-test             # read-only inventory: OS, GPU/driver, GL/EGL, ROS 2, Gazebo, Ogre2,
                                            # Vivado/Vitis/XRT, JTAG/UART, network; prints the next steps
scripts/setup_host.sh                       # apt (ROS 2 Jazzy, ros_gz, vision_msgs, git-lfs), weights, rosdep, colcon build
source /opt/ros/jazzy/setup.bash && source ros2_ws/install/setup.bash
export SPLICEV_HIL_ROOT=$PWD
python3 -m pytest -q                        # ROS-free suite
```

Detector weights live in [`weights/`](../weights/README.md) (Git LFS, SHA-256 in
`weights/manifest.json`); `setup_host.sh` pulls them, or by hand:

```bash
git lfs install --local && git lfs pull                  # committed weights
python3 -m splicev_hil weights fetch                     # anything listed but absent, from its source
python3 -m splicev_hil weights check                     # every file present and matching
```

Detector extras (only for the comparators that need them). PyTorch and Ultralytics go in a venv
that sees the ROS packages; `numpy<2` keeps the numpy ROS is built against:

```bash
python3 -m venv --system-site-packages ~/venvs/splicev
~/venvs/splicev/bin/pip install "numpy<2" ultralytics    # Dpub (YOLO26-S, weights/yolo26/yolo26s.pt)
export PYTHONPATH=$HOME/venvs/splicev/lib/python3.12/site-packages:$PYTHONPATH   # in every shell that runs it
# the SPLICE-V implementation (DFP32 and board runners) is the artifact around this folder;
# export SPLICEV_REPO=<checkout> selects another one
```

Container alternative: `docker build -f docker/Dockerfile.workstation -t splicev-hil:jazzy .`

## 2. First episode (plumbing, Phase 2)

```bash
scripts/run_sim.sh                          # smoke world, mock detector, Gazebo GUI, realtime
```

Expected: the GUI opens paused, the driver starts the world once perception and controller
are up, the camera follows the ego, red mannequins get green boxes in the *Detector overlay*
panel, red/amber columns appear above confirmed hazards, the ego brakes for the crossing
mannequin, and the episode ends after 20 s of simulation time. The run directory is under
`runs/interactive/`.

Evaluate it:

```bash
python3 -m splicev_hil evaluate runs/interactive/<run_id>
```

### Crowded scenes in the GUI, with YOLO26-S

Four shipped worlds put many people in view at once, hidden behind parked vehicles, crossing
through each other in both directions, walking along the sidewalks and standing at a stop
(family `crowd_crossing`, [the figure](figures/examples/10_crowded_scenes.png)):

| world | pedestrians | speed, TTC | light |
|---|---|---|---|
| `crowd_crossing` | 4 + 2 crossing, 4 walking, 3 standing | 30 km/h, 2.0 s | noon |
| `crowd_intertwined` | 6 + 4 crossing in interleaved lanes 0.6 m apart, 6 walking, 4 standing | 30 km/h, 2.0 s | noon |
| `crowd_dusk_dense` | 8 + 6 crossing, 6 walking, 5 standing | 40 km/h, 1.8 s | dusk |
| `crowd_night` | 5 + 3 crossing in lanes 1 m apart, 4 walking, 3 standing | 30 km/h, 2.0 s | night, street lights |

The published YOLO26-S needs ultralytics and torch on the Python that ROS uses (once:
`python3 -m venv --system-site-packages ~/venvs/splicev && ~/venvs/splicev/bin/pip install "numpy<2" ultralytics`),
made visible in the shell that starts the episodes:

```bash
export PYTHONPATH=$HOME/venvs/splicev/lib/python3.12/site-packages:$PYTHONPATH
scripts/showcase.sh                      # the four crowd worlds, one after the other, YOLO26-S on the GPU
scripts/showcase.sh crowd_intertwined    # one world
scripts/showcase.sh configs/backends/ultralytics_yolo26n.yaml crowd_dusk_dense   # another detector
scripts/showcase.sh configs/backends/oracle_perfect.yaml crowd_night             # the oracle (ground truth)
scripts/showcase.sh crowd_crossing -- mode:=lockstep                            # lockstep instead of realtime
```

Each world opens in the Gazebo GUI; the *Detector overlay* panel shows the detector's boxes on
the frame it processed and the 3D view follows the ego. A world ends by itself after its episode
(about 25 s of simulation time); closing the window ends it early and goes on to the next; Ctrl-C
stops the showcase.
At the end the episodes are evaluated and put on one contact sheet (the overlay every 2 s from
1 s before the first crossing, one row per world, labelled with contact, minimum separation and
recall over all / heavily occluded / crowded persons): `runs/showcase/<date-time>/contact_sheet.jpg`,
with the evaluations in `contact_sheet.md`. One world by hand:

```bash
scripts/run_sim.sh ros2_ws/src/splicev_gazebo/worlds/examples/crowd_intertwined configs/backends/ultralytics_dpub.yaml
```

Grids of crowd scenes for statistics: [section 6](#6-campaigns-phases-36), `configs/experiments/crowd.yaml`.

## 3. Scenario grids

```bash
python3 -m splicev_hil scenarios configs/experiments/phase5_occlusion.yaml --out generated_worlds/phase5
```

One bundle per scenario id (`world.sdf`, `scenario.json`, `bridge.yaml`, `labels.json`) plus
`index.json`. The shipped examples (`ros2_ws/src/splicev_gazebo/worlds/examples`) are
generated the same way.

## 4. The board

YOLO26 on the board, every Gazebo detection computed there ([versal/README.md](../versal/README.md)):

```bash
python3 scripts/versal.py probe petalinux@<board-ip>
python3 scripts/versal.py export --model s --raw
python3 scripts/versal.py runtime
python3 scripts/versal.py deploy petalinux@<board-ip> --release releases/yolo26s-640 --check --start
python3 scripts/versal.py detect <board-ip>
scripts/showcase.sh configs/backends/local/board-yolo26s-640.yaml crowd_crossing -- mode:=lockstep
```

The mock runner, for transport, admission and power-window studies:

```bash
board/deploy.sh root@<board> --profile configs/boards/te0950.yaml --start mock
python3 -m splicev_hil probe --host <board> --clock-samples 32 --hwmon        # identity, clock offset, rails
python3 -m splicev_hil replay-bench --host <board> --cameras 1 --rate 30 --periods 300
```

Then point a backend config at the board (`configs/backends/board_mock.yaml`: `host`,
`port`) and run an episode through it:

```bash
scripts/run_sim.sh ros2_ws/src/splicev_gazebo/worlds/examples/smoke configs/backends/board_mock.yaml
```

Rails: copy `configs/boards/rails.example.json`, map each rail to its hwmon files from the
`probe --hwmon` inventory, set `scope`, and pass it with `--rail-map` to `serve`.

## 5. Conformance (Phase 1 and before/after every board session)

```bash
python3 -m splicev_hil splicev-slice --backend reference --seeds 0 1 2
python3 -m splicev_hil splicev-slice --backend emulated  --seeds 0 1 2
python3 -m splicev_hil splicev-slice --backend board --xclbin <xclbin> --release <release.json>
```

## 6. Campaigns (Phases 3–6)

```bash
# plan only
python3 scripts/run_experiment.py configs/experiments/phase5_occlusion.yaml --dry-run | head
# one comparator, primary timing mode, first ten episodes
python3 scripts/run_experiment.py configs/experiments/phase5_occlusion.yaml \
    --only oracle-perfect --timing lockstep-deployment --max 10
# everything (resumable: finished run ids are skipped)
python3 scripts/run_experiment.py configs/experiments/phase5_occlusion.yaml
```

The runner evaluates finished runs, writes `runs/<experiment>/comparison_<timing>.md` against
the experiment's baseline (when the baseline has run), and `runs/<experiment>/campaign.md`
(+ `.csv`, `.json`): every run's decision chain taken apart link by link -- emergence → first
visible (**vis**) → k-of-n confirmation (**det**) → result usable (**lat**) → first BRAKE tick
(**ctl**) -- beside the theory's critical delay δ\*, the remaining budget δ\* − δ and the margin
the theory predicts for the measured brake onset; per comparator, AP50 / MR-2 on the pooled
frames, recall by stratum (all, reachable = visible share ≥ `vis_min`, visibility, distance,
visible height, crowd), the detector's own stage split and pooled latency percentiles (B1–B4;
in lockstep the latency the controller saw). Hazard events count from the pedestrian's
trigger. Every run is evaluated afresh (`--cached` reuses `metrics.json`). Re-run it on any set
of runs:

```bash
python3 -m splicev_hil campaign runs/phase5_occlusion --config configs/experiments/phase5_occlusion.yaml
```

Before Phase 5, pass the V-tests of [`08_experiment_plan.md`](08_experiment_plan.md).

The crowd campaign (YOLO26-N/S/M on the GPU and the oracle, 16 cells × 3 seeds, lockstep with
each detector's measured latency; [design](08_experiment_plan.md#crowded-crossings)) runs the
same way, headless; `--gui` shows every episode:

```bash
export PYTHONPATH=$HOME/venvs/splicev/lib/python3.12/site-packages:$PYTHONPATH
python3 scripts/run_experiment.py configs/experiments/crowd.yaml --dry-run | tail -3       # 192 episodes
python3 scripts/run_experiment.py configs/experiments/crowd.yaml --only oracle-perfect --max 4   # a first look
python3 scripts/run_experiment.py configs/experiments/crowd.yaml                           # all, resumable
```

For crowd runs the campaign's *scene* column reads `crowd <group>+<counter> <spacing>`, contact
and minimum separation are over every hazard pedestrian (the nearest is named), and δ\* is the
crowd's ([theory](02_theory.md#2-the-decision-budget)), with the pedestrian that sets it.

## 7. Recording a bag (optional)

```bash
scripts/record_bag.sh runs/bags/<name>            # results, control, truth, odometry
scripts/record_bag.sh runs/bags/<name> --images   # plus camera and overlay images
```

## 8. Launch arguments

`experiment.launch.py`:

| argument | default | meaning |
|---|---|---|
| `scenario_dir` | — | a generated bundle |
| `backend_config` | `configs/backends/mock.yaml` | detector backend |
| `comparator` | backend file stem | name used for pairing and reports |
| `mode` | `realtime` | `realtime` or `lockstep` |
| `latency_mode` | `auto` | `auto` (realtime: none, lockstep: deployment), `none`, `measured`, `deployment` |
| `deployment_fixed_ms`, `deployment_preprocess_ms` | 0 | declared terms of the deployment latency |
| `enable_motion` | `false` | the controller commands zero speed unless true |
| `frame_wait_s` | 5 | lockstep: wall-clock wait for a frame before it is reported late |
| `phase` | `aligned` | triggered cameras: `aligned` or `staggered` |
| `record`, `run_root`, `run_id`, `notes` | `true`, `runs`, auto, — | recorder |
| `gui`, `headless_rendering`, `follow_ego`, `verbosity` | `true`, `false`, `true`, 3 | Gazebo |
| `gz_partition` | per launch | Gazebo transport partition; `run_sim.sh` and `run_experiment.py` set it per run and stop what outlives the launch (`scripts/gz_reap.py <partition>`) |
| `egl_vendor` | `auto` | `auto`: NVIDIA's EGL alone when the NVIDIA driver runs; `system`: unchanged; or a vendor JSON |

## 9. Troubleshooting

| symptom | cause and remedy |
|---|---|
| `world control service not available` | the bridge did not start or the world name differs; check `bridge.yaml` and `ros2 service list`. With a bridge build that ignores service entries in YAML, bridge the service on the command line: `ros2 run ros_gz_bridge parameter_bridge /world/splicev/control@ros_gz_interfaces/srv/ControlWorld` |
| black camera image, `Ogre2` errors | GPU driver/EGL: `scripts/doctor.sh --render-test` names the renderer Ogre2 used; try `headless_rendering:=true` with the NVIDIA driver, or `LIBGL_ALWAYS_SOFTWARE=1` (slow) |
| `unable to find plugin splicev_...` | the workspace is not sourced (`GZ_SIM_SYSTEM_PLUGIN_PATH` comes from `splicev_gz_plugins`) |
| actors missing | first run downloads `walk.dae` from Fuel into `~/.gz/fuel`; use the `smoke` family offline |
| `NOT_READY` from the board | the `splicev` runner lacks `splicev_ps.frame` (G10) or a deployable release; use `--runner mock` |
| many `DROPPED_BUSY` in realtime | the link or backend is slower than the camera rate; use lockstep, 10 GbE, or `max_in_flight: 2` |
| lockstep warns `capture offset learned` | normal on the first frame of each camera (Gazebo's capture convention) |
| lockstep `frame(s) unresolved` | the backend timed out; the frame is resolved as TIMEOUT and reported late; check `result_timeout_s` |
| oracle results `NOT_READY` | its truth (bounding-box cameras) did not arrive within `truth_wait_s` (default 2 s); raise it under software rendering |
| `gazebo-1 failed to terminate … escalating to SIGTERM` at the end | Gazebo did not stop within 20 s of SIGINT (older builds started it through `/bin/sh`, which never passed SIGINT on); the episode is already recorded. `run_sim.sh` and `run_experiment.py` then stop whatever of the run is left (same `GZ_PARTITION`); check with `pgrep -af "gz sim"` |
| `Escalating to SIGKILL on [Gazebo Sim GUI]` at the end | normal: the Gazebo GUI ignores SIGINT, so `gz sim` kills it after 5 s, then stops the server |
| `libEGL warning: … driver (null)`, `failed to create dri2 screen` | Mesa's EGL probing the NVIDIA GPU; harmless. `egl_vendor:=auto` (default) gives EGL the NVIDIA vendor alone when the NVIDIA driver runs |
| `Ogre2Marker … Invalid Marker type [7]` | an old build of `splicev_gz_plugins` (text markers); rebuild the workspace |
| first-run diagnosis | run the manual **gazebo-diagnostics** workflow (or its steps locally): Gazebo systems alone, then one lockstep episode and `scripts/summarize_run.py` |
