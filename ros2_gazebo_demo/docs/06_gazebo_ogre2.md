# Gazebo Harmonic and Ogre2: the virtual vehicle

## Scenario → world

A scenario is a frozen `ScenarioSpec` (family, factor levels, seed). Its canonical JSON is
hashed into the 12-character `scenario_id`; comparators are paired by this id, so every
detector sees the same pedestrians, occluders, lighting and trigger distances.
`splicev-hil scenarios <experiment.yaml>` writes one bundle per scenario:

| file | content |
|---|---|
| `world.sdf` | Gazebo Harmonic world, SDF 1.10 |
| `scenario.json` | the spec (+ id) read by perception, controller, recorder and driver |
| `bridge.yaml` | ros_gz_bridge topics and the world-control service |
| `labels.json` | Label-system id → instance, COCO class, role |

Families (`splicev_hil/scenarios/families.py`):

* `occluded_crossing` — the Phase 5 study. The ego drives in the right lane; a pedestrian
  steps out from behind a parked van (or SUV/box) when the ego's front bumper is
  `v0 · (TTC + t_emerge)` from the crossing line; optional second pedestrian overlapping it
  (`overlap: none | partial | heavy`), distractors on the far sidewalk, lighting
  `noon | dusk | overcast | night`, seeded jitter. The ego starts at rest with a run-up long
  enough to reach `v0` before the trigger.
* `smoke` — red primitive mannequins and a slow ego: the mock detector's target.
* `multicam` — `occluded_crossing` with N cameras (front + roof ring), optionally triggered
  (Phase 6).

## World content

* **Systems:** Physics (DART, 1 ms step), UserCommands, SceneBroadcaster, Sensors with
  `render_engine ogre2`, and `splicev::PerceptionMarkers`.
* **Scene:** a directional sun with Ogre2 shadows (or street lights at night), ambient and
  background per lighting level; asphalt, lane markings, parking strips, kerbs, sidewalks and
  seeded building facades.
* **Ego:** chassis, four wheels, Ackermann steering (`gz-sim-ackermann-steering-system`, input
  `/model/ego/cmd_vel_safe`), an exact ground-truth `OdometryPublisher`
  (`/model/ego/odometry_gt`, 100 Hz), `splicev::CommandWatchdog`, and per camera:
  * an RGB camera, R8G8B8, 640×640, 30 Hz, HFOV 70°, explicit intrinsics, camera-info topic;
  * two colocated `boundingbox_camera` sensors with identical pose and intrinsics,
    `box_type` `2d` (visible) and `full_2d`, giving each labelled instance's visible and full
    (amodal, clipped) box per frame.
* **Pedestrians:** skinned Fuel actors (`walk.dae`) or primitive labelled mannequins, each with a
  `gz::sim::systems::Label` and `splicev::PedestrianScript`. People whose whole path lies on a
  sidewalk stand on its 0.12 m slab (`<height_offset>`), not in it.
* **Occluders:** vans, SUVs, sedans, box trucks (windscreen, four or six wheels), boxes and
  street-light poles; labelled (COCO car) or unlabelled scenery.
* **Crowd worlds** (`crowd_crossing`, `crowd_intertwined`, `crowd_dusk_dense`, `crowd_night`):
  13–25 actors -- a group behind a parked row, a counter-flow from behind a far-side vehicle in
  the lanes between the group's, walkers on both sidewalks, a row of people at a stop -- and
  8–10 occluders. Run them with [`scripts/showcase.sh`](../scripts/showcase.sh)
  ([runbook](10_runbook.md#crowded-scenes-in-the-gui-with-yolo26-s)).

## The three systems of this repository

| system | where | what it does |
|---|---|---|
| `splicev::PedestrianScript` | actor or model | waits until the ego's front-bumper gap to the start line falls below `<trigger_gap>` (or until `<start_delay>`), then walks start → end at `<speed>`. Actors: sets the trajectory pose (`world = origin · trajectory`) and advances animation time with distance walked; static mannequins: sets the Pose component; dynamic models: world-pose command. Publishes ground positions as `Pose_V` (100 Hz; names carried in the pose header's `child_frame_id`, which ros_gz_bridge maps to `TFMessage`). The same rule is implemented in `splicev_hil.scenarios.truth`, so the evaluator reconstructs every position. |
| `splicev::CommandWatchdog` | ego model | forwards `/ego/cmd_vel` to the Ackermann system with declared acceleration/deceleration limits; with no command for `<timeout>` s of simulation time it stops the vehicle at `<timeout_decel>`; before the first command the vehicle holds still (motion is opt-in). Runs inside gz-sim, so it outlives every ROS process. |
| `splicev::PerceptionMarkers` | world | turns the controller's hazards (`/splicev/hazards_gz`, `Pose_V`) into Ogre2 markers: red columns for confirmed hazards in or entering the corridor, amber for confirmed tracks, green for candidates, a white line strip for the ego corridor. |

## The GUI

`splicev_gazebo/config/gui.config` (Harmonic `gz-gui` format):

* **3D View** — `MinimalScene` with `engine ogre2`, scene manager, interactive view control,
  `CameraTracking` (the launch file asks it to follow the ego from 14 m behind, 6 m up),
  `MarkerManager` (for the perception markers), entity selection and context menu;
* **World control** (starts paused) and **World stats** (sim time, real time, RTF, iterations);
* **Detector overlay** — `ImageDisplay` on `/splicev/overlay`: the comparator's boxes drawn on
  the very frame it processed, with backend kind, model version, status, host latency, device
  interval and simulation age;
* **Front camera** — `ImageDisplay` on `/ego/front/image` (topic picker enabled for other
  cameras).

## Rendering and timing facts the experiment relies on

* Sensors render at the first physics iteration at or after each period boundary
  (30 Hz → captures at 34, 67, 100 ms with 1 ms steps). The lockstep driver predicts these
  instants and learns a one-step offset from the first observed `camera_info` stamps.
* The Sensors system waits for the previous render before continuing, so every capture stamp
  corresponds to the world state of that iteration.
* Image, camera info and both bounding-box outputs of one camera share the capture stamp; the
  perception and recorder pair them by stamp.
* Gazebo cameras are global-shutter and noise-free unless noise is configured; exposure,
  rolling shutter and ISP latency are outside the simulation (see
  [`05_measurement_boundaries.md`](05_measurement_boundaries.md)).

## Running headless

On a server without a display, start the server only with EGL rendering:

```bash
ros2 launch splicev_bringup experiment.launch.py scenario_dir:=... gui:=false headless_rendering:=true
```

Ogre2 needs an OpenGL 3.3+ capable driver (NVIDIA proprietary driver recommended). Shadows
and street lights dominate rendering cost; a 640×640 RGB camera plus two bounding-box cameras
render well above 30 Hz on a recent discrete GPU, which keeps the realtime factor near 1 in
realtime runs. Lockstep runs do not depend on rendering speed.

## Assets

Fuel actors are downloaded once into `~/.gz/fuel` (the `walk.dae` mesh named in
`sdf.WALK_DAE`). The `smoke` family needs no download. Example bundles are shipped in
`ros2_ws/src/splicev_gazebo/worlds/examples` and checked against the generator by the test
suite.
