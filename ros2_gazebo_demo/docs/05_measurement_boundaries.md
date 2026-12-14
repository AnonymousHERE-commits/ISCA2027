# Measurement boundaries

A latency number is meaningful only with its start event, end event and clock. The
manuscript's boundary is **preprocessed input in DDR → decoded candidates in DDR** on the
VE2302 (Table 3 caption). The vehicle experiment needs more boundaries, and it keeps them
apart.

## Timing fields

Each `FrameResult` carries timestamps; the prefix names the clock (`splicev_hil/results.py`).

| field | clock | event |
|---|---|---|
| `stamp_sim_ns` | simulation | capture (image header stamp = render instant) |
| `t_callback_ns` | workstation | frame callback entered the perception pipeline |
| `t_dispatch_ns` | workstation | frame left the admission slot (service began) |
| `t_send_start_ns` / `t_send_done_ns` | workstation | FRAME message start / last byte to the socket |
| `t_infer_start_ns` / `t_infer_done_ns` | workstation | local inference (GPU backends) |
| `t_result_ns` | workstation | result available to the pipeline |
| `t_publish_ns` | workstation | detections published |
| `t_recv_start_ns` / `t_recv_done_ns` | board | first byte read / frame received and validated |
| `t_queue_done_ns` | board | frame taken from the board admission slot |
| `t_pre_done_ns` | board | preprocessing finished (model input in DDR) |
| `t_dev_start_ns` / `t_dev_done_ns` | board | first issue to the device / decoded candidates in DDR |
| `t_post_done_ns` | board | candidates converted to detections |
| `t_send_ns` | board | RESULT message started |

## Boundaries

| id | name | interval | includes | clock |
|---|---|---|---|---|
| B1 | **device service** (manuscript boundary) | `t_dev_start → t_dev_done` | device execution only | board |
| B2 | board response | `t_recv_done → t_send` | board queueing, preprocessing, device, postprocessing | board |
| B3 | host callback-to-result | `t_callback → t_result` | host admission, serialisation, Ethernet both ways, B2 | workstation |
| B4 | simulation age at publication | `stamp_sim → t_resolved_sim` | render, bridge, B3, publication — on the sim clock | simulation |
| B5 | capture-to-command | capture → first control tick that uses the result | perception delay + controller period quantisation | simulation |

* **B1** is the only interval comparable to the manuscript's Table 3. It is produced only by
  the `splicev` runner on the VE2302 (`HARDWARE`/`H`); the board service labels every other
  runner's interval accordingly (`MOCK` emulation, native int8, YOLO26 on the A72 cores
  `SOFTWARE`/`Dpub`, YOLO26 on the NPU IP `HARDWARE`/`npu-*`).
* **B3** is not a sensor-to-command latency: it starts after Gazebo rendering and ROS
  delivery. For raw RGB8 640×640 frames over 1 GbE, serialisation alone is 9.8304 ms per
  frame, about four times B1 (`docs/generated/budget.md`).
* **B5** is what the vehicle experiences. In realtime runs it is whatever the bench produces;
  in lockstep runs it is set by the controller's latency injection.

## Latency injection in lockstep runs

The controller releases each result at

| `latency_mode` | release time |
|---|---|
| `none` | capture (realtime runs only) |
| `measured` | capture + B3 of that frame (the bench as it is, Ethernet included) |
| `deployment` | capture + declared fixed terms + B2 of that frame (no Ethernet); workstation detectors use their local inference interval; the oracle uses its declared service interval, so waiting for rendered truth never enters the injected latency |
| `declared` | capture + `declared_latency_ms`, the same for every frame and every comparator (lockstep only): a detector measured elsewhere — or a CPU stand-in — is placed at a declared operating point, e.g. SPLICE-V's 2.532 ms or native-int8's 2.515 ms |

`deployment` models a vehicle where the camera feeds the VE2302 directly (MIPI/GMSL into the
PL or a PCIe/AXI path) and the decision runs next to the detector. The declared terms
(`deployment_preprocess_ms`, `deployment_fixed_ms`) default to zero and are recorded in
every run's manifest. Gazebo renders a global-shutter image instantaneously at the capture
stamp; sensor exposure, rolling-shutter readout and ISP time are not modelled and enter only
through the declared fixed terms.

The release is applied at the controller's 50 Hz ticks, so B5 is quantised to the control
period. This quantisation is identical for every comparator.

**Pacing.** A lockstep run pauses the world while the detector works, so on its own it would
let a detector answer every frame however long each answer takes: with latency injection, a
detector of 30 answers per second and a 3 s delay each, which no single board is. The
perception node therefore paces the detector in simulation time (`splicev_hil/pacing.py`,
launch argument `pace_by_detector`, on in lockstep): a new frame is sent only once the previous
result has been released under the run's latency mode; frames captured meanwhile are resolved
at once as `DROPPED_BUSY`, which is what the realtime pipeline does with frames that arrive
while the detector is busy. Detectors faster than the camera period never drop a frame, so runs
of the GPU, oracle and mock comparators are unchanged; a slow detector is answered as often as
it could answer, and its coverage shows in the drop rate. With `declared`, the declared latency
also sets the detection rate (100 ms: 10 frames per simulated second).

**Running on while the detector works.** When no result can be released earlier than a known
time H after its capture (H is `declared_latency_ms` with `declared`, the declared fixed and
preprocessing terms with `deployment`), the world does not have to wait at the capture. The
episode driver (`lockstep_driver.py`, launch argument `pipelined`, on by default) steps the world
to a boundary b only once the controller has acknowledged (`/splicev/control_ack`) every frame
captured at or before b − H, that is, once it holds every result due by b. Each result is
therefore applied at the control tick it would have been applied at had the world waited, and
the detector's admissions (above) are the same; B5 and the drop pattern are unchanged. The
detector now works while the world renders and the controller ticks, and with `paced` (on) the
driver spreads the steps evenly over the detector's measured round trip, never faster than
`max_rtf` times real time. Only the wall-clock pace changes (`sim_per_wall` in
`/splicev/lockstep_stats`), and B4 now includes the simulated time that passed while the
detector worked (at most H). With `measured`, or `deployment` without declared terms, H is 0
and the world waits at every capture as before.

## Clock synchronisation

The workstation sends PINGs; the board answers PONG with its receive and send times. For each
exchange `offset = ((t2 − t1) + (t3 − t4)) / 2` and `delay = (t4 − t1) − (t3 − t2)`; the
estimator keeps the exchange with the smallest delay in a window (minimum filter) and reports
half that delay as the uncertainty, plus a fitted drift. Board timestamps are converted only
to report the uplink/downlink split; B1, B2 and B3 never need conversion.

## Energy

Energy per frame follows the manuscript's model `E(R) = 1000 P_idle / R + E_dyn` (mJ, R in
frames/s). On the board, the workstation opens a power window (`power_start`), keeps the
offered load constant, closes it (`power_stop`) and divides the integrated rail energy by the
frames **completed** inside the window. The protocol mirrors run M5: five interleaved runs
per condition, 60 s windows after 30 s of warm-up. Which hwmon channel measures which rail,
and whether the scope is the SoC rails or the whole board, is declared in a rail map
(`configs/boards/rails.example.json`); a run without a declared scope reports
`scope: undeclared` and its energy is not compared with the manuscript.

## What is *not* measured

* the manuscript's quality metrics on its datasets (the HIL measures detection on rendered
  frames, with Gazebo's bounding-box cameras as truth);
* the PL cycle counters' meaning beyond what the runtime reports (`device_cycles`);
* any value from the manuscript: those are hypotheses in `splicev_hil/manuscript.py`.
