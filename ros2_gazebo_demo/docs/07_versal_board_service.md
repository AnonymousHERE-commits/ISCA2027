# The Versal VE2302 board service

The detector under test runs on the VE2302; the vehicle runs in Gazebo on the workstation.
The board service connects them with a small binary protocol and measures, on the board's
own clock, where every millisecond of a frame goes.

```mermaid
sequenceDiagram
  participant P as perception node (workstation)
  participant R as reader thread (board)
  participant Q as admission (one slot per camera)
  participant W as worker (owns the device)
  participant D as AIE-ML + PL (xclbin)
  P->>R: FRAME (40-byte header + RGB8 640x640)
  Note over R: t_recv_start, t_recv_done
  R->>Q: offer (replaces a pending frame of the same camera -> DROPPED_BUSY)
  Q->>W: take (t_queue_done)
  W->>W: preprocess (t_pre_done)
  W->>D: submit (t_dev_start)
  D-->>W: decoded candidates in DDR (t_dev_done)
  W->>W: postprocess (t_post_done)
  W-->>P: RESULT (t_send) with status, detections, Q0.15 scores, counters, cycles
```

## Protocol (SVH1)

Every message is a 32-byte header (`<4sHHIQIII`: magic `SVH1`, version, type, flags, seq,
body length, body CRC, header CRC) and a body. Types: HELLO/HELLO_ACK (JSON identity),
FRAME, RESULT, PING/PONG (clock offset), PROBE/PROBE_RESULT (inventory, rails, power
windows), BYE, ERROR. The header CRC is always checked; the FRAME body CRC is optional because
a table-driven CRC-32 of 1.2 MB costs milliseconds on a Cortex-A72 (`frame_crc: false` in the
timing configs; TCP checksums remain). A RESULT carries the status, backend kind, model
version, capture stamp, the eight board timestamps, device cycles, detections (24 bytes each)
with Q0.15 class-score codes, and a JSON tail of counters.

## Threads and admission

* `accept` — accepts workstation connections;
* `reader` (one per connection) — decodes, answers PING/HELLO/PROBE immediately, offers frames
  to admission;
* `worker` (exactly one) — owns the runner and the device; serves admission in the declared
  order (`fifo`, `round_robin`, `priority`); sends every result.

Each camera owns one replaceable pending slot; a frame already in service is never preempted.
Optional `max_queue_ms` drops frames that waited too long (`DROPPED_STALE`). CPU affinity
(`io_cpus`, `worker_cpus`) and `SCHED_FIFO` priority are applied from the board profile
(`configs/boards/*.yaml`) when permitted.

## Runners

| runner | label | needs | status |
|---|---|---|---|
| `mock` | `MOCK`/`mock` | nothing | colour-blob detector with an optional emulated device interval (`--mock-service-ms 2.499`), for transport, admission and power-window studies; never a detection claim |
| `yolo26 --engine ort` | `SOFTWARE`/`Dpub` | a YOLO26 release (`scripts/versal.py export`); numpy and onnxruntime, shipped with a self-contained Python | the published YOLO26 on the two Cortex-A72 cores (FP32), checked box for box against the workstation; the board computes every detection of the Gazebo loop ([versal/README.md](../versal/README.md), stage A) |
| `yolo26 --engine vart` | `HARDWARE`/`npu-int8` (`npu-bf16`, `npu-mixed`) | a Vitis AI 6.1 NPU snapshot in the release and a board image with the NPU IP and VART | YOLO26 on the AIE-ML through the NPU IP; agreement with FP32 reported ([versal/vitis_ai](../versal/vitis_ai/README.md), stage B) |
| `splicev` | `HARDWARE`/`H` | `splicev_ps.frame.FrameSession` (gate G10 of the implementation), a deployable `release.json`, the xclbin | refuses to start until G10 and a deployable manifest exist (`NotReadyError`) |
| `splicev-native` | `HARDWARE`/`native-int8` | the native YOLO26-S int8 build on the same array (Table 3 "same array" row) | same full-frame contract |

The full-frame contract the implementation must provide (`board/frame_api.py`):

```python
class FrameSession:                       # splicev_ps/frame.py
    def __init__(self, release_json, graph_mode="auto", timeout_ms=1000): ...
    identity: dict      # manifest_sha256, xclbin_sha256, checkpoint hash, board, tools, deployable
    input_spec: dict    # width, height, channel order, layout, dtype, scale, zero point
    class_names: list
    def submit(self, frame, frame_id) -> FrameOutput: ...
class FrameOutput:
    candidates: np.ndarray   # (N, 6) [x0, y0, x1, y1, score, class] in input pixels
    score_q15: np.ndarray    # Q0.15 class-score codes p = floor(sigma(l) * gamma)
    counters: dict           # F, budget exits, caps, clamps, saturations, abstentions, skips
    device_cycles: int
    t_issue_ns: int          # first issue (manuscript execution start)
    t_done_ns: int           # decoded candidates in DDR
```

Every hardware result is bound to the checkout commit and the release's manifest and xclbin
hashes, reported in HELLO_ACK and recorded in each run manifest.

## Conformance before and after every session

`splicev-hil splicev-slice --backend reference|emulated|board` runs the implementation's toy
vertical slice (gate G07) and compares the six P1 boundaries (ids, admissibility mask,
retained sources, ΔV, logits, candidates) bit for bit. Run it before and after every board
session; once G10 exists the same comparison runs on rendered frames (Phase 4).

## Power

`board/power.py` samples hwmon channels named in a rail map
(`configs/boards/rails.example.json`): power directly, or current × voltage. The workstation
opens and closes windows with PROBE commands; the service integrates energy and divides by
frames completed in the window. The scope (`soc-rails`, `board`, `undeclared`) is part of
every energy record, because the Tria VE2302 SOM named in the manuscript and the Trenz
TE0950 used by the implementation expose different monitors.

## Boards

| profile | file | notes |
|---|---|---|
| Trenz TE0950-03 | `configs/boards/te0950.yaml` | the implementation's board |
| Tria VE2302 SOM | `configs/boards/tria_ve2302.yaml` | the board named in the manuscript (run M5) |

Record the board in every run (`probe` prints inventory, kernel, CPU set and rails).

## Deploying

YOLO26 (stages A and B) goes to the board with `scripts/versal.py`, without root and without a
system service: `probe`, `export`, `runtime`, `deploy --check --start`, `detect`, then Gazebo
with the backend file that deploy writes ([versal/README.md](../versal/README.md)). The mock and
SPLICE-V runners use the systemd units:

```bash
# on the workstation: copy the ROS-free core and the service unit to the board
board/deploy.sh root@10.161.0.15            # rsync splicev_hil + configs, install the unit
# on the board
systemctl start splicev-hil-mock            # mock runner, port 9900
splicev-hil serve --runner splicev --splicev-repo ~/splicev --release <release.json> \
    --board-profile configs/boards/te0950.yaml --rail-map configs/boards/te0950_rails.json   # made from rails.example.json
# from the workstation
splicev-hil probe --host 10.161.0.15 --clock-samples 32 --hwmon
splicev-hil replay-bench --host 10.161.0.15 --cameras 1 --rate 30 --power
```

The service needs only Python 3 and numpy on the board (plus `pyxrt` for hardware runners).

## Transport limits of the bench

Raw RGB8 640×640 frames are 1,228,800 bytes; at 1 GbE each takes 9.8304 ms to serialise, and
four 30 frame/s cameras saturate the link (`docs/generated/load.md`). Phase 6 therefore
reports board-side intervals (B1, B2) for the device questions and uses 10 GbE (or
board-local replay) when the transport must not limit the arrival process.
