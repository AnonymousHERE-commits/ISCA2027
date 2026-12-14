# The detector of the Gazebo loop on the Versal board

Gazebo renders the scene on the workstation; the perception node sends every camera frame over
Ethernet to the VE2302 board; the board runs the detector and sends the detections back; the
controller acts on them. The workstation computes no detection when a board backend is
selected.

```mermaid
sequenceDiagram
  participant G as Gazebo (workstation)
  participant P as perception node (workstation)
  participant B as board service (VE2302)
  participant E as engine: A72 cores / AIE-ML NPU
  G->>P: camera frame (640x640 RGB)
  P->>B: FRAME over TCP (SVH1)
  B->>B: letterbox to the model input
  B->>E: model
  E-->>B: outputs
  B->>B: decode, boxes back to camera pixels
  B-->>P: RESULT: detections + the board's own timestamps
  P->>G: /detections -> controller (lockstep: the simulation waits for the board)
```

## Stages

| stage | on the board | what it needs | state |
|---|---|---|---|
| **A** | YOLO26 (published weights, FP32) on the two Cortex-A72 cores, ONNX Runtime | any aarch64 Linux on the board with SSH (PetaLinux or Ubuntu); nothing installed there | ready: `scripts/versal.py` (below); tested on aarch64 in CI |
| **B** | YOLO26 on the AIE-ML through the Vitis AI 6.1 NPU IP for the VE2302 (INT8, BF16 or mixed) | the NPU IP licence, a board image with the NPU IP and VART, a Docker machine for the snapshot | files ready ([`vitis_ai/`](vitis_ai/README.md)); runs once such an image exists |
| **C** | SPLICE-V (the graph-wavelet neck) on the AIE-ML and the PL | the implementation of this artifact ([repository root](../../README.md)) and its full-frame session (gate G10) | conformance slice runs (reference, emulated); G10 open |

The three share one board service and one protocol, so Gazebo, the perception node and the
evaluation do not change between them; only the backend file changes. Every result carries
its kind and model version (`SOFTWARE`/`Dpub` for A, `HARDWARE`/`npu-int8` for B,
`HARDWARE`/`H` for C), the release name and the SHA-256 of the weights it came from.

## Stage A: YOLO26 on the A72 cores

On the workstation, in this folder (`ros2_gazebo_demo/` of the artifact clone).
None of these steps changes the workstation's system: the export uses the project venv, the
board's Python is assembled in `releases/`, and everything reaches the board over SSH. On the
board everything lives in `~/splicev-hil` of the login user: no root, no package manager, no
system service.

```bash
git pull
~/venvs/splicev/bin/pip install onnxruntime onnx onnxslim     # export tools, into the venv only

# 1. what the board has (OS, CPU, glibc, Python, Vitis AI); saved in releases/board/<ip>.probe.txt
python3 scripts/versal.py probe petalinux@<board-ip>

# 2. the release: YOLO26-S as ONNX (end2end head; --raw adds the head the NPU path uses),
#    checked against Ultralytics on Gazebo frames, with parity data for the board
python3 scripts/versal.py export --model s --raw

# 3. the board's Python: CPython for aarch64 + numpy, onnxruntime, pyyaml wheels (downloaded once)
python3 scripts/versal.py runtime

# 4. copy code, runtime and release; check the board against the workstation; start the service
python3 scripts/versal.py deploy petalinux@<board-ip> --release releases/yolo26s-640 --check --start

# 5. sample Gazebo frames through the board: overlay sheet in releases/board/<ip>_detections.jpg
python3 scripts/versal.py detect <board-ip>

# 6. Gazebo with the board in the loop (backend file written by deploy); two kinds of runs:
#    functional: every detection the controller uses comes from the board, timing declared
scripts/showcase.sh configs/backends/local/board-yolo26s-640.yaml crowd_crossing -- mode:=lockstep \
    latency_mode:=declared declared_latency_ms:=100
#    timing-faithful: the board's own time per frame (the lockstep default)
scripts/showcase.sh configs/backends/local/board-yolo26s-640.yaml crowd_crossing -- mode:=lockstep

# the road band only (below): a release that skips the bonnet and the rows above any head
python3 scripts/versal.py export --model n --imgsz 320 --band 64:416      # -> releases/yolo26n-320x192
python3 scripts/versal.py deploy petalinux@<board-ip> --release releases/yolo26n-320x192 --check --start

python3 scripts/versal.py stop petalinux@<board-ip>        # status | logs | start as well
```

The service lives in a background SSH connection from the workstation: some board images
(systemd with `KillUserProcesses`, per-connection SSH units) end every process of an SSH session
when the session closes, so `start` and `deploy --start` keep that connection open with no time
limit, and `stop` ends the service and the connection. Before Gazebo starts, `run_sim.sh` (and
so `showcase.sh`) asks the board service for its identity and starts nothing when it does not
answer.

Which head. YOLO26 has two: an NMS-free one-to-one head and a one-to-many head that needs NMS.
Which one Ultralytics' `predict` uses by default depends on the Ultralytics release (its
documentation describes switching with `nms`), so the export runs Ultralytics in its default
mode and with the one-to-one head, compares both with both exported heads, and makes the head
that reproduces the default the release's default. The board then computes what the
workstation backend `configs/backends/ultralytics_dpub.yaml` computes with the same
Ultralytics. In CI (Ultralytics 8.4.216, YOLO26-N, the 16 sample frames) the default predict
and the one-to-one head agree detection for detection (40 of 40 at a 0.25 threshold), while
the one-to-many head with NMS differs on 20; the export prints this table for your model and
keeps it in `release.json`, at 0.25 and at the board's threshold. The board uses the same
threshold as that backend (0.05; `deploy --conf`). To pin a head on the workstation side, add
`nms: false` (one-to-one) or `nms: true` to the Ultralytics backend file.

`check` (step 4) runs the release's parity frames on the board and compares every detection
with the workstation's ONNX Runtime output: same class, IoU ≥ 0.9 and the scores, for every
detection 0.03 above the threshold. It passes only when nothing is unmatched, and prints the
engine time per frame on the A72 cores (mean, p50, p95). The same report is
`python3 scripts/versal.py check petalinux@<board-ip>`.

Timing in the loop. In lockstep (`mode:=lockstep`) the simulation waits for the board, and
the detector takes a new frame only once its previous result has been released in simulation
time (capture plus the injected latency); frames captured meanwhile are resolved at once as
`DROPPED_BUSY`, as on a real busy board ([measurement boundaries](../docs/05_measurement_boundaries.md)).
The injected latency decides what the run shows:

* **Timing-faithful** (`latency_mode` `deployment`, the lockstep default): the latency is the
  board's own time per frame (B2). YOLO26-S on the A72 cores takes about 3 s per frame (a
  complete lockstep episode on the TE0950: 711 frames in 2182 s), so it answers one frame per
  ~3 s of simulated time. The controller needs perception younger than 0.25 s
  (`max_obs_age_s` in `configs/controller.yaml`) and brings the vehicle to a controlled stop in
  its first 12 m, about 90 m short of the crossing in `crowd_crossing`, where a pedestrian is
  about 9 px tall in the 640-px image: too small to detect, so the overlay stays almost empty,
  and the crossing pedestrians, started by the vehicle's approach, never start. That is the
  correct outcome for this detector on this processor.
* **Functional** (`latency_mode:=declared declared_latency_ms:=100`): the board computes every
  detection the controller uses, 10 per simulated second, placed at a declared 100 ms latency.
  The vehicle drives into the scene and reacts to the board's boxes. The wall time is about
  237 frames × the board's time per frame for `crowd_crossing` (S: about 12 minutes); the
  board's own times are still recorded for every frame.

`latency_mode:=measured` uses the bench's time including Ethernet (B3). In `realtime` mode the
wall clock paces the board the same way. Gazebo's Play and Step buttons are hidden in lockstep:
the episode driver alone advances the world, and stops the run if anything else does.

Pace of the live window. With `declared_latency_ms:=100` the board takes 237 of
`crowd_crossing`'s 711 frames (one per 100 ms of simulated time; with a value below the 33 ms
camera period it takes all 711, the slowest setting). A result is then never released before
100 ms after its capture, so the world does not have to stand still while the board computes:
the episode driver lets it run on, rendering and ticking the controller, up to the release, and
only requires the controller to hold the result before the world reaches it (`pipelined:=true`,
the default with a declared latency). It also spreads the steps over the board's measured round
trip (`paced:=true`, never faster than `max_rtf:=1.0` times real time), so the scene moves at
one steady pace instead of in bursts, at the rate the board allows: about 0.1 s of simulated
time per board round trip. What the vehicle experiences is unchanged (the same releases on the
simulated clock). The episode's last log line gives the pace (`sim_per_wall`) and the board's
round trip. `scripts/showcase.sh --video ...` keeps every overlay frame and writes
`<run>/overlay.mp4`, which plays the episode at the speed of simulated time
(`scripts/run_video.py`); `-- keep_open:=true` leaves Gazebo open and paused after the episode.

The road band: more speed or more resolution on the same cores. Below row 415.8 every frame
shows the vehicle's own bonnet, and the rows above 64 lie above the head of a 2 m pedestrian even
at the bumper (row 81): a full-frame release spends about 45 % of its arithmetic on rows where
no pedestrian can appear. `export --band 64:416` makes a release that sees only rows 64-416,
scaled to `--imgsz` wide; boxes come back in full-frame pixels, and the board crops before it
resizes (`InputSpec.roi`):

| release | model input | resolution on the road | pixels vs. the 320 full frame |
|---|---|---|---|
| `--imgsz 320` (full frame) | 320 x 320 | half | 100 % |
| `--imgsz 320 --band 64:416` | 320 x 192 | half | 60 % |
| `--imgsz 480 --band 64:416` | 480 x 288 | three quarters | 135 % |
| `--imgsz 640 --band 64:416` | 640 x 352 | full | 220 % |
| `--imgsz 640` (full frame) | 640 x 640 | full | 400 % |

The A72's time per frame grows with the pixels; `versal.py check` measures it for each release.

What the A72 cores can do. Stage A runs the detector on the two Cortex-A72 cores only; the
AIE-ML array and the PL are idle. Two A72 cores at their highest clock (1.65 GHz) execute at
most about 53 GFLOP/s in FP32 (two 128-bit multiply-accumulate pipes per core), while YOLO26-N
at 640 needs 5.5 GFLOPs per frame (Ultralytics' summary at export): even perfectly efficient
code needs about 0.1 s per frame there, and YOLO26-S measured about 3 s. No CPU setting brings
the board within the controller's 0.25 s, let alone the camera's 33 ms; a smaller input
(`export --imgsz 320`, a quarter of the arithmetic) only narrows the gap. The VE2302's AIE-ML
array is rated at 23 INT8 TOPS dense: real-time detection on this board is stage B (the Vitis AI
NPU IP) or stage C (SPLICE-V).

The other sizes: `--model n|m|l|x` (the five checkpoints are in `weights/yolo26/`), then deploy
that release; `--imgsz 320` exports a smaller input. The deploy writes one backend file per
release (`configs/backends/local/`, not tracked by git) and names the release in it; the board
serves the release it was deployed with last, and a run with another release's file stops
before Gazebo starts and prints the deploy command that switches the board.

What the cylinders show. The 3-D markers are the controller's own estimate of each pedestrian,
drawn where it places the pedestrian at that control tick: the last board result moved on by
the track's velocity to the present, the point its gap and lateral offset are measured to (red:
a confirmed pedestrian in, or about to enter, the vehicle's corridor; amber: confirmed, not in
the way; green: not yet confirmed). The front camera sits behind the bonnet, which hides the
road closer than 5.9 m to the bumper (image rows below 415.8 of 640). A pedestrian that close
has its legs cut off by the bonnet, so the bottom of its box is not its feet; the controller
ranges such a box from its top edge with the height its track measured while the feet were
visible (`ros2_ws/src/splicev_hil/splicev_hil/control/ranging.py`). A box whose bottom lies on a
nearer pedestrian's box is treated the same way, people on the 0.12 m sidewalks are intersected
with the slab, every observation carries an uncertainty that grows with range, and a pedestrian
who walks out of the 70° view beside the bumper keeps its track for up to 2 s. Before, the box
bottom was read as the feet: inside 5.9 m the estimate stayed at about 5.9 m while the
pedestrian came closer, and its lateral offset grew until it left the corridor, so the brake was
released and the vehicle drove on into the crossing pedestrians. Each track has one column,
drawn around the body (the box bottom is the near edge of the feet, so the column sits one
pedestrian radius further along the line of sight); its colour changes in place, and the column
of a track that ends is deleted at once. Columns used to be keyed by colour as well and left to
expire: marker lifetimes count simulated time, which in a lockstep run passes several times
slower than the wall clock, so every change of state left the old column standing where the
pedestrian had been. Replaying the recorded Gazebo
episode in `examples/data/gazebo_demo` (YOLO26-S boxes) through the controller's tracker, the
gap error inside 5.9 m was 3.6 m rms and is now 0.4 m, the lateral error 1.6 m and now 0.2 m
(`test_ranging.py`). Each run's report (`contact_sheet.md` of a showcase) lists every hazard
pedestrian with its minimum separation, contact and impact speed, and for runs recorded from
this version on, where the controller placed the pedestrians against where they were.

### If something does not work

| symptom | what to do |
|---|---|
| `give the board as user@address` | the login user is needed (PetaLinux: `petalinux`; Ubuntu images: `ubuntu`) |
| password asked several times | the first command opens a shared connection for 3 minutes; an SSH key (`ssh-copy-id petalinux@<board-ip>`) removes the prompts |
| `tar: invalid option -- 'z'` on the board | its tar has no gzip: `deploy ... --no-gzip` |
| runtime wheels refused | the probe prints the board's glibc; `runtime --glibc 2.NN --force` with that value |
| the check reports unmatched detections | compare `releases/<name>/export_report.json` (workstation ONNX vs Ultralytics) and the check's frame list; the release, runtime and code are all hashed, so a mismatch is a real numerical difference |
| `no answer from <ip>:9902` after `--start` | `python3 scripts/versal.py logs petalinux@<board-ip>`; a firewall on the board must let TCP 9902 in |
| `run_sim: nothing started` / `no board service at <ip>:9902` | the board service is not running: `python3 scripts/versal.py start petalinux@<board-ip>`; `logs` shows how the last one ended (`SIGTERM received`: something on the board stopped it) |
| Gazebo ran but no boxes, the overlay says `DISCONNECTED` | the same: the board did not answer during the run (before the pre-run check, a run started anyway); start the service and run again |
| the vehicle stops in the first seconds and few boxes appear (overlay `OK`) | a timing-faithful run with a slow board: the controller stops when perception is older than 0.25 s. For the board's detections in a driving scene use the functional run (`latency_mode:=declared declared_latency_ms:=100`) |
| the window moves in bursts | with a declared latency the driver now runs the world on while the board works, at a steady pace (`pipelined`, `paced`); with `latency_mode` none or measured it must wait for every frame the board takes. `--video` gives a replay at the speed of simulated time |
| columns trail behind the pedestrians | old columns of a track that changed state or ended; this version keeps one column per track and deletes ended ones (rebuild: the marker plugin is C++) |
| Gazebo closes by itself | the episode ended (23.7 s of simulated time for `crowd_crossing`); `-- keep_open:=true` keeps it open |
| the vehicle drives into pedestrians close in front of it; the cylinders sit ahead of or beside them | the box bottom of a pedestrian closer than 5.9 m is the bonnet's edge, not the feet; this version ranges such boxes from the head (above). `git pull`, rebuild, run again; `contact_sheet.md` lists every pedestrian's minimum separation |
| `the board serves yolo26n-320, but this backend file is for yolo26n-640` | the board serves the release deployed last: run the printed `deploy ... --release ... --start`, or use the backend file of the release it serves |
| `This is no longer a lockstep run; stopping` | something advanced the world besides the driver (Play in an older GUI layout); run again without touching Play |
| home directory in RAM (the probe says so) | the board forgets the deploy on power-off: deploy again (the runtime is re-sent only when it changed) |

## Stage B: YOLO26 on the AIE-ML (Vitis AI 6.1 NPU)

[`vitis_ai/README.md`](vitis_ai/README.md): the release's raw head is quantized on Gazebo frames
prepared by the board's own letterbox, compiled into an NPU snapshot for
`VE2302_NPU_IP_O00_A032_M1` (or the half-size `..._A016_M1`) in the Vitis AI Docker, added to
the release, and deployed with `--engine vart`. The board service, protocol, check and Gazebo
command stay as in stage A; the check then reports agreement with FP32 instead of requiring it.

Your own weights. `export --weights weights/<family>/<file>.pt` (with `--imgsz`, `--band` as
above) makes a release of an Ultralytics checkpoint of your own, named after the file
(`weights/mine/my-model.pt` -> `releases/my-model-320x192`). A SPLICE detector checkpoint
(`splice_det`) is refused: its neck runs the linkage and exchange through the integer reference
on the CPU inside the forward pass, so it does not become one ONNX graph; it runs on the
workstation (`python3 -m splicev_hil weights inspect <file>`, [weights](../weights/README.md))
and on the board as SPLICE-V (stage C).

## Stage C: SPLICE-V

The implementation is this artifact ([repository root](../../README.md),
[build and run](../../docs/BUILD_AND_RUN.md)); its host checks run from the repository root:

```bash
cd .. && make check-generated && make test && make host-cpp && make emulate
```

The board service already runs its conformance slice (`python3 -m splicev_hil splicev-slice
--backend reference|emulated`, bit-exact at the six boundaries) and starts the full-frame
runner (`--runner splicev`) as soon as the implementation provides the frame session (G10), a
deployable release manifest and the xclbin. SPLICE-V training stays on the GPU cluster; the
board only runs inference.

## Files

| path | what |
|---|---|
| `scripts/versal.py` | probe, export, runtime, deploy, check, detect, start/stop/status/logs, calib, npu-add |
| `ros2_ws/src/splicev_hil/splicev_hil/board/yolo26.py` | the board-side runner: release check, ONNX Runtime and VART engines, decoding, self-check |
| `ros2_ws/src/splicev_hil/splicev_hil/board/server.py` | the board service (protocol, admission, worker, board-clock timestamps) |
| `samples/gazebo_front/` | 16 raw front-camera frames of the crowd worlds (parity and calibration) |
| `vitis_ai/make_snapshot.py` | the NPU snapshot step, run in the Vitis AI Docker |
| `splicev/` | the SPLICE-V implementation package |
| `releases/` (not tracked) | releases, board runtime, probe reports, detection sheets |
