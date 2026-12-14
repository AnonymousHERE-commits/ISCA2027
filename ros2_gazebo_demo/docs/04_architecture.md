# System architecture

The experiment puts the SPLICE-V detector in the perception loop of a simulated vehicle.
Gazebo Harmonic renders the scene with Ogre2; ROS 2 Jazzy carries frames to a detector
backend and the detector's results to a fixed controller; the controller drives the vehicle
in the same simulation. The detector can run on the workstation (published YOLO26-S, SPLICE
FP32) or on the Versal VE2302 through a small binary protocol, so the same scenario is
replayed, frame for frame, against every comparator.

```mermaid
flowchart LR
  subgraph GZ["Gazebo Harmonic server (gz-sim 8, Ogre2)"]
    W["generated world.sdf<br/>road, occluders, actors, lights"]
    CAM["RGB camera 640x640 @30 Hz<br/>+ bbox cameras box_type 2d (visible) / full_2d"]
    PED["splicev::PedestrianScript<br/>distance-triggered walkers"]
    WD["splicev::CommandWatchdog<br/>rate limits, timeout stop"]
    ACK["AckermannSteering + OdometryPublisher"]
    MK["splicev::PerceptionMarkers<br/>3-D hazard columns"]
  end
  GUI["Gazebo GUI (Ogre2 MinimalScene)<br/>overlay + raw camera panels"]
  BR["ros_gz_bridge<br/>bridge.yaml of the scenario"]
  subgraph ROS["ROS 2 Jazzy (workstation)"]
    PER["splicev_perception<br/>admission + backend"]
    CTL["splicev_control<br/>tracker, hazards, braking law"]
    REC["splicev_evaluation recorder<br/>run directory"]
    EPI["episode driver<br/>realtime start/stop or lockstep"]
  end
  subgraph BACK["detector backends"]
    MOCK["mock / oracle"]
    DPUB["Dpub: YOLO26-S (GPU)"]
    DFP["DFP32: SPLICE (GPU)"]
    REM["remote client"]
  end
  subgraph BOARD["VE2302 board service (PS, Python)"]
    SRV["SVH1 server<br/>admission, timing, power windows"]
    RUN["runner: mock | splicev (H) | splicev-native"]
    DEV["AIE-ML array + PL engines (xclbin)"]
  end
  CAM -->|/ego/front/image| BR --> PER
  CAM -->|gt_visible, gt_full| BR --> REC
  PER --> MOCK & DPUB & DFP & REM
  REM <-->|TCP, SVH1| SRV --> RUN --> DEV
  PER -->|/splicev/results_json| CTL
  PER -->|/splicev/results_json| REC
  ACK -->|/ego/odometry_gt| BR --> CTL
  CTL -->|/ego/cmd_vel| BR --> WD --> ACK
  CTL -->|/splicev/hazards_gz| BR --> MK
  PER -->|/splicev/overlay| BR --> GUI
  PED -->|/splicev/truth/pedestrians| BR --> REC
  EPI <-->|/world/splicev/control| BR
```

## Packages

| package | build | role |
|---|---|---|
| `splicev_hil` | ament_python + pip | ROS-free core: protocol, board service, pipeline, backends, control, tracking, scenarios → SDF, kinematic and load simulators, evaluation and statistics, manuscript registry, contract audit, CLI (`splicev-hil`). Runs on the workstation and on the VE2302 PS (numpy only). |
| `splicev_interfaces` | ament_cmake | messages: `FrameTiming`, `PerceptionHealth`, `Hazard`, `HazardArray`, `ControlState` |
| `splicev_gz_plugins` | ament_cmake (C++17, gz-sim 8) | `PedestrianScript`, `CommandWatchdog`, `PerceptionMarkers` systems |
| `splicev_gazebo` | ament_cmake | GUI layout (`config/gui.config`), example scenario bundles, resource-path hook |
| `splicev_perception` | ament_python | perception node; image/box conversions; truth cache for the oracle |
| `splicev_control` | ament_python | controller node; ego history and latency release (ROS-free helpers) |
| `splicev_evaluation` | ament_python | recorder, episode/lockstep driver, camera trigger |
| `splicev_bringup` | ament_python | `world.launch.py`, `experiment.launch.py`, launch helpers |

## Topics

| topic (ROS side) | type | producer → consumer |
|---|---|---|
| `/ego/<cam>/image` | `sensor_msgs/Image` (rgb8) | Gazebo camera → perception |
| `/ego/<cam>/camera_info` | `sensor_msgs/CameraInfo` | Gazebo camera → lockstep driver (capture stamps) |
| `/ego/<cam>/gt_visible`, `/gt_full` | `vision_msgs/Detection2DArray` | bbox cameras → recorder, oracle backend |
| `/ego/<cam>/trigger` | `std_msgs/Bool` | camera trigger → triggered cameras (Phase 6) |
| `/splicev/<cam>/detections` | `vision_msgs/Detection2DArray` | perception → any consumer (stamp = capture) |
| `/splicev/<cam>/timing` | `splicev_interfaces/FrameTiming` | perception → driver, dashboards |
| `/splicev/results_json` | `std_msgs/String` (FrameResult JSON) | perception → controller, recorder |
| `/splicev/health` | `PerceptionHealth` | perception → recorder |
| `/splicev/backend_identity` | `std_msgs/String` (latched) | perception → recorder, driver |
| `/splicev/overlay` | `sensor_msgs/Image` | perception → Gazebo GUI image panel |
| `/ego/odometry_gt` | `nav_msgs/Odometry` | OdometryPublisher → controller, recorder |
| `/ego/cmd_vel` | `geometry_msgs/Twist` | controller → CommandWatchdog → Ackermann |
| `/ego/watchdog` | `std_msgs/String` | CommandWatchdog → recorder |
| `/splicev/control_state` | `ControlState` | controller → recorder, driver |
| `/splicev/hazards`, `/splicev/hazards_gz` | `HazardArray`, `tf2_msgs/TFMessage` | controller → recorder, PerceptionMarkers |
| `/splicev/truth/pedestrians` | `tf2_msgs/TFMessage` | PedestrianScript → recorder |
| `/splicev/episode_done` | `std_msgs/Bool` | driver → recorder |
| `/world/<world>/control` | `ros_gz_interfaces/srv/ControlWorld` | driver → Gazebo |
| `/clock` | `rosgraph_msgs/Clock` | Gazebo → all nodes (`use_sim_time`) |

## Separation of truth and perception

Ground truth (bounding-box cameras, pedestrian poses) reaches only the recorder and the
`oracle` backend. The controller sees detections and the declared ego-state input
(`/ego/odometry_gt`, identical for every comparator). The oracle backend is labelled
`ORACLE`/`oracle` in every result and never enters a detector comparison; it gives the
controller's upper bound and tests the harness end to end.

## Clock domains

| clock | where | used for |
|---|---|---|
| simulation (`/clock`) | Gazebo, all ROS nodes | capture stamps, controller, injected latency, events |
| workstation monotonic | perception node, backends | `t_callback_ns … t_publish_ns` |
| board monotonic | board service | `t_recv_start_ns … t_send_ns`, device interval |

Durations are always taken within one clock. The NTP-style estimator (`clocksync.py`) maps
board time to workstation time only to *report* the uplink/downlink split, with its
uncertainty (half the minimum round trip). See
[`05_measurement_boundaries.md`](05_measurement_boundaries.md).

## Modes

* **realtime** — the world runs freely on the simulation clock; the perception delay is what
  it is on this bench (render, bridge, backend, network). Use for plumbing, demonstrations and
  Phase 6 timing (triggered cameras).
* **lockstep** — the driver advances the paused world boundary by boundary (camera captures and
  control ticks); the world never passes a capture until its frame is resolved, nor a control
  tick until the controller has ticked. The controller re-applies latency on the simulation
  clock (`deployment`: board response without the bench's Ethernet; `measured`: the bench's
  host latency). Detector wall-clock speed then cannot change what the vehicle experiences.

Both modes load the world paused; the episode driver starts it (realtime) or steps it
(lockstep) once perception and controller are up, and ends the episode at the scenario's
`duration_s`.

## Every frame resolves once

Each offered frame produces exactly one result: `OK`, `DROPPED_BUSY` (replaced by a newer frame
of the same camera before service), `DROPPED_STALE`, `REJECTED_FORMAT`, `BACKEND_ERROR`,
`TIMEOUT`, `DISCONNECTED` or `NOT_READY`. Admission keeps one replaceable slot per camera on
the workstation *and* on the board, so an overloaded link or device produces counted drops,
not a backlog of ever older frames. Drops and faults are recorded and enter the coverage and
health statistics; they are never silently discarded.
