# Experiment plan

The manuscript evaluates SPLICE-V at the accelerator boundary on COCO and CrowdHuman. This
plan takes the same detector into a closed perception–control loop: a vehicle in an
Ogre2-rendered street must detect a pedestrian emerging from behind an occluder and brake.
The question is whether the detector's measured properties — occlusion robustness
(heavy MR⁻² 62.3 → 51.1 fp32, 62.4 → 51.6 ref), latency at the DDR boundary, multi-camera
service and energy — change vehicle outcomes, and by how much.

## Comparators

| name | model version | where | backend config |
|---|---|---|---|
| `dpub-yolo26s-gpu` | Dpub — published YOLO26-S | workstation GPU | `configs/backends/ultralytics_dpub.yaml` |
| `splice-e-fp32-gpu` | DFP32 — SPLICE arm (e), gate on | workstation GPU | `configs/backends/splice_dfp32.yaml` (needs image-trained checkpoint, gate G04) |
| `native-int8-ve2302` | native-int8 — YOLO26-S on the same array | VE2302 | `configs/backends/board_native.yaml` |
| `splicev-e-ve2302` | H — SPLICE-V (e) on the VE2302 | VE2302 | `configs/backends/board_splicev.yaml` (needs G10 + deployable manifest) |
| `oracle-perfect` | oracle — controller upper bound | workstation | `configs/backends/oracle_perfect.yaml` |

`mock` and `board-mock` are plumbing detectors (Phase 2) and never enter a comparison.

## Phases

| phase | purpose | status of prerequisites |
|---|---|---|
| **P1** conformance slice | G07 toy slice on reference / emulated device / board; six P1 boundaries bit-exact | reference and emulated: runnable now (tests pass against the implementation of this artifact); board: needs xclbin |
| **P2** plumbing | `smoke` world, mock detector in-process and through the board service (`board-mock`); frame identity, channel order, overlay alignment, timing accounting, drops | runnable now |
| **P3** software comparators | Dpub and DFP32 in the loop; rendered-domain detection quality against bounding-box-camera truth, by visibility stratum | Dpub: runnable; DFP32: needs G04 checkpoint |
| **P4** board bring-up | H and native-int8: conformance on rendered frames, B1/B2 latency distributions, power windows | needs G10, deployable manifest, xclbin |
| **P5** occluded crossing | paired closed-loop grid (below), lockstep-deployment primary, lockstep-measured and realtime secondary | needs P3/P4 comparators |
| **P6** multi-camera | 1/3/6/9 triggered cameras, aligned vs staggered, FIFO vs priority; response latency per camera; energy per completed frame | mock now (service emulation); H after P4 |

## Validation tests of the harness (V-tests)

Each must pass before results of the phase that depends on it are reported.

| id | test | instrument | pass rule |
|---|---|---|---|
| V1 | frame identity and channel order | mock on `smoke`: red mannequins at known projections | detections overlap truth boxes (IoU ≥ 0.5) in ≥ 99 % of frames where visible; overlay boxes align |
| V2 | accounting | every offered frame resolves once | offered = OK + drops + faults per camera, per run |
| V3 | truth geometry | bounding-box cameras vs projection of the scenario geometry (`CameraModel.box_of_points`) | median IoU ≥ 0.9 for unoccluded pedestrians |
| V4 | controller bound | oracle-perfect in lockstep on the Phase 5 grid | no collision where the braking model allows a stop (kinematic study predicts which) |
| V5 | lockstep invariance | oracle with emulated service 0 / 50 / 200 ms in lockstep-deployment | identical trajectories and events across the three (wall speed must not matter) |
| V6 | latency injection | lockstep with known injected latency | brake onset shifts by the injected latency ± one control period |
| V7 | board conformance | `splicev-slice` before and after each board session; Phase 4 rendered-frame comparison | zero mismatches at the six boundaries |
| V8 | power windows | idle vs loaded windows, mock emulation | energy per completed frame decreases with offered rate as `E(R)` predicts in shape |
| V9 | clock offset | PING/PONG minimum filter | reported uncertainty ≤ 0.1 ms on the bench link |

## Phase 5 design

* **Grid** (`configs/experiments/phase5_occlusion.yaml`): ego speed {40, 50} km/h × time to
  crossing {1.4, 1.6, 2.0} s × overlap {none, partial, heavy} × lighting {noon, dusk} × van
  occluder × 5 seeds = 180 scenarios per comparator and timing mode. TTC 2.0 s is the
  non-critical control.
* **Pairing:** comparators share scenario ids; every comparison is paired by scenario.
* **Fixed controller** (`configs/controller.yaml`): ground-plane hazard assessment from
  bottom-centre rays (a box whose bottom is the bonnet's edge or a nearer object's box is
  ranged from its top edge and the track's measured height instead, `control/ranging.py`),
  constant-velocity tracker with range-dependent measurement covariance, 2-of-3 confirmation latched until the track
  is deleted (five consecutive misses), corridor ±1.6 m with predicted entry,
  TTC/required-deceleration trigger, latched braking held at the reached deceleration through
  perception dropouts (`hold_after_clear_s`), perception-health policy (stop on stale or
  faulted perception). Identical for every comparator. Without the latch and the hold, a
  detector with modest per-frame recall would release a brake already applied at every
  second miss, and the comparison would measure the controller's fragility instead of the
  detector ([theory](02_theory.md#5-the-decision-delay), example 05).
* **Primary outcomes** (per scenario, `splicev_hil/evaluation/events.py`):
  `first_reliable` (k-of-n confirmation applied to truth), `decision_delay`
  (reliable result available − first visible), `gap_at_reliable`, `min_separation`,
  `collision`, `impact_speed`.
* **Secondary:** recall by visibility stratum (heavy < 0.65), AP and log-average miss rate on
  rendered frames (`detection_metrics.py`) -- over persons only: the labelled parked vehicles in
  the same frames are neither persons to find nor absorbers of person boxes -- false brakes,
  coverage (OK share), B1/B2/B3 distributions, energy per completed frame on the board.

## Crowded crossings

The occluded crossing has one or two pedestrians; detection in crowds -- people hiding people,
walking through each other's image region in both directions -- is the regime the SPLICE neck is
built for. `configs/experiments/crowd.yaml`:

* **Scenes** (`crowd_crossing`): a group steps out from behind a parked row while a counter-flow
  crosses through it in interleaved lanes; walkers on both sidewalks and a row of people at a
  stop are distractors. No two pedestrians intersect and nobody walks through a vehicle (tested).
* **Grid:** group {4, 8} × counter-flow {0, 4} × lane spacing {tight 0.6 m, loose 1.0 m} ×
  light {noon, dusk} at 30 km/h with TTC 2.0 s to the first pedestrian, 3 seeds: 48 scenarios.
* **Comparators:** YOLO26-N, -S (baseline), -M on the workstation GPU, the oracle as bound;
  lockstep, each detector's measured latency. 192 episodes.
* **Outcomes:** contact and minimum separation over every hazard pedestrian; brake onset after
  the first emergence against the crowd's critical delay $\delta^\ast_{\text{crowd}} = \min_j \delta^\ast_j$
  ([theory](02_theory.md#2-the-decision-budget)) -- set by the nearest lane, so a cell's budget
  follows from its geometry, not from the declared TTC; recall in the strata *crowd* (full-box
  IoU ≥ 0.3 with another person), *heavy* (visible < 65 %) and *reachable*; AP50 and MR-2 on the
  pooled frames; false brakes (walkers and the stop are in view all the time).
* **What it can and cannot say:** a scenario family of synthetic actors rendered by Ogre2 -- recall
  differences between detectors on these frames are measured; how they transfer to real crowds
  is not.

## Hypotheses and tests

| id | hypothesis | metric | test |
|---|---|---|---|
| H1 | SPLICE (DFP32, H) reaches reliable detection earlier than Dpub (native-int8) in heavy-occlusion cells | paired Δ`decision_delay`, Δ`min_separation` | paired bootstrap (10,000 resamples, scenario-level), one-sided; Holm across the H1 family |
| H1c | fewer collisions | collision indicator | exact McNemar on discordant pairs; Wilson intervals per comparator |
| H2 | at the deployment boundary the latency difference between H and native-int8 does not change outcomes | Δ outcomes under lockstep-deployment vs a latency-swapped control | equivalence margin on `min_separation` declared before the run |
| H3 | the forward camera's response latency under nine aligned cameras is restored by priority admission | per-camera p99 B2 | descriptive with run-to-run intervals (five interleaved runs) |
| H4 | energy per completed frame at 30 and 270 frames/s follows `E(R)` with measured idle power | mJ/frame | interleaved runs, 60 s windows after 30 s warm-up; report idle and dynamic power separately |
| H5 | H equals the integer reference on rendered frames | mismatches at six boundaries | zero-tolerance |

Statistics live in `splicev_hil/evaluation/statistics.py` (paired bootstrap, exact McNemar,
Wilson, Holm). `splicev-hil compare` pairs runs by scenario id and writes a Markdown report.

## Sample size

Two instruments size the campaign before it runs ([statistics](03_statistics.md#4-power-and-sample-size)):

* `splicev_hil.evaluation.power` -- exact McNemar power and pairs needed for a difference in
  contact probability, detectable paired-mean differences for delays and separations
  (`examples/08_power.py`);
* `splicev-hil kinematic configs/experiments/kinematic_power.yaml` -- the closed loop without
  ROS on the same scenarios, with *illustrative* oracle profiles and declared timing presets
  (`versal-deployment`, `versal-hil-1gbe`); `examples/05_closed_loop.py` shows that its
  contact rates fall inside the theory's bracket.

The profiles are not estimates of YOLO26-S or SPLICE-V. Re-run both with the per-frame recalls
measured in Phase 3 before fixing the Phase 5 seed count.

## Threats to validity

| threat | handling |
|---|---|
| rendered-domain gap (Ogre2 imagery ≠ camera imagery; detectors trained on COCO/CrowdHuman) | report rendered-domain AP/recall per comparator (P3); compare comparators only with each other on identical frames; no claim transfers to real roads |
| range confound: monocular ground-plane range from the box bottom favours amodal boxes | boxes whose bottom is hidden (bonnet, nearer object) are ranged from the head; report range bias per comparator (`hazard_positions` in each run's metrics); repeat P5 with the declared depth range option (`HazardAssessor.range_fn`) given to every comparator |
| bench transport (1 GbE adds ~9.8 ms per frame) | lockstep-deployment as primary; realtime and lockstep-measured as secondary |
| global-shutter, noise-free rendering | declared fixed terms in `deployment` mode; optional sensor noise as a factor |
| controller simplicity | fixed and documented; oracle bound (V4) shows its ceiling |
| implementation profile (development manifest or a deployment export) | hardware results are labelled with the checkout's commit and manifest hash ([source and validation guide](../../docs/STATUS.md)) |
| board identity (Tria SOM vs TE0950) | board and rail scope recorded per run; energy compared with the manuscript only for the same board class |

## Outputs

Each run writes a directory (`splicev_hil/recording.py`): `run_manifest.json` (scenario,
comparator identity, backend kind, model version, latency mode, checkout commit),
`scenario.json`, and JSONL streams `frames`, `truth`, `ego`, `pedestrians`, `control`,
`events`. `splicev-hil evaluate <run>` writes `metrics.json`; `splicev-hil campaign <runs…>` writes
`campaign.md` (the decision chain per run and cell beside the theory); `splicev-hil compare <runs…>
--baseline <name>` writes the paired comparison.
