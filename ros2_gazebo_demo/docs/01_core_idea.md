# The core idea

SPLICE-V is a graph-wavelet object detector mapped onto the AMD Versal AI Edge VE2302 (AIE-ML
array + programmable logic). The manuscript measures it where an accelerator paper ends: at the
DDR boundary of the device — accuracy on COCO and CrowdHuman, a capped-frame latency of
2.532 ms, a knee of 400 frames/s, 21.09 mJ of dynamic energy per frame.

This repository carries the same detector one boundary further, into the perception loop of a
vehicle, and asks:

> **Do the detector's properties at the device boundary change what a vehicle does when a
> pedestrian steps out from behind a parked van — and if so, by how much, and under which
> conditions?**

It answers in three layers that check each other: closed-form models of the decision
([theory](02_theory.md)), a kinematic closed loop without rendering (seconds per episode), and
hardware-in-the-loop episodes in a Gazebo Harmonic world rendered by Ogre2, with the detector
either on the workstation or on the VE2302 behind a small binary protocol.

![YOLO26-S in the loop](figures/gazebo/hero.jpg)

## 1. The chain

A detector cannot touch the vehicle directly. Everything it does reaches the brake through one
quantity — the **decision delay** `δ`, the time from the pedestrian's emergence to brake onset —
and the vehicle's outcome follows from `δ` and the geometry alone:

```mermaid
flowchart LR
    A["<b>detector property</b><br/>per-frame recall under occlusion<br/>latency L, service A<br/>cameras per device"] --> B["<b>decision delay δ</b><br/>visibility + phase<br/>+ k-of-n confirmation<br/>+ L + control tick"]
    B --> C["<b>stopping margin</b><br/>v · (δ* − δ)<br/>δ* = TTC − (r + d(v)) / v"]
    C --> D["<b>outcome</b><br/>stop or contact<br/>minimum separation"]
```

Each arrow is a model with its own test ([theory](02_theory.md),
`ros2_ws/src/splicev_hil/test/test_theory.py`):

* `d(v)` is the controller's jerk-limited stopping distance including the speed-loop lag
  (10.84 m at 40 km/h; 10.62 m with the 50 Hz discrete law);
* `δ*` is the latest brake onset that still stops at the pedestrian (0.62 s at 40 km/h with a
  declared time-to-crossing of 1.6 s);
* the margin is linear in the delay: **every millisecond costs `v` millimetres** — 11.1 mm
  at 40 km/h.

The kinematic closed loop confirms the last link without any free parameter: whatever the
detector, every episode's minimum separation lies on the theory's margin line
([example 05](figures/examples/05_closed_loop.png), panel c).

## 2. What each SPLICE-V property is worth on the road

| property (manuscript) | enters the loop as | worth at 40 km/h | conditions |
|---|---|---|---|
| occlusion robustness: heavy-occlusion MR⁻² 62.3 → 51.1 % | per-frame recall when the pedestrian emerges → fewer frames to a 2-of-3 confirmation | 72 ms → **0.81 m** (illustrative: independent frames at the log-average operating point) | critical band only |
| latency of the split: 2.828 → 2.532 ms (−0.297 ms) | `L` in the decision delay | **3.3 mm**; it moves the brake onset by a whole 20 ms tick with probability 1.5 % | never decisive alone |
| capped-frame latency 2.532 ms | `L` | 28 mm | — |
| nine cameras on one device, triggered together | queueing: camera 9 completes at 22.5 ms | 0.25 m for the last camera | avoided by staggering triggers (every camera then gets 2.499 ms) |
| energy 21.09 mJ dynamic, 7 W idle | not in the loop | 254.4 mJ/frame at 30 fr/s, 92 % idle | the 5 % margin of Table 6 vanishes at +11.4 mW of idle-power difference |

![What each effect is worth](figures/examples/04_confirmation.png)

The table is the core of the argument. Once a device answers in 2.5 ms, **accuracy under
occlusion is worth two orders of magnitude more than the next fraction of a millisecond**:
a frame of confirmation is 37 cm, the split's latency saving is 3 mm. The vehicle experiment
is therefore designed to measure detection under occlusion in the loop, with the device timing
re-applied exactly (lockstep), not to race the bench.

## 3. When does it make sense? Three regimes

For a crossing at speed `v` and time-to-crossing `TTC`, the budget left for the detector is the
critical delay minus what the fixed pipeline needs anyway (visibility, the tracker's verdict,
latency, the control tick):

* **infeasible** — `δ*` lies below what even a perfect detector needs: contact for everyone;
* **critical** — a perfect detector stops, a weaker one may not: *the only regime where
  detectors can differ*;
* **slack** — even the weaker detector stops: outcomes are identical, only the stopping
  distance differs.

![Regimes over speed and time-to-crossing](figures/examples/03_decision_budget.png)

At 40 km/h the critical band spans TTC ≈ 1.25–2.0 s; at TTC 1.35 s the contact probability of
the two illustrative recalls differs by 0.18. Outside the band no detector improvement can show
up in vehicle outcomes, which is why the Phase 5 grid ([plan](08_experiment_plan.md)) places
its cells at 40 and 50 km/h with TTC 1.4 and 1.6 s, and keeps 2.0 s as the near-slack control.

| speed | TTC | `d(v)` (50 Hz) | `δ*` | budget (frames) | P(contact): perfect | SPLICE-V-like | YOLO26-S-like | regime |
|---|---|---|---|---|---|---|---|---|
| 40 km/h | 1.4 s | 10.62 m | 0.422 s | 5.3 | 0.00 | 0.05–0.19 | 0.17–0.36 | critical |
| 40 km/h | 1.6 s | 10.62 m | 0.624 s | 11.4 | 0.00 | 0.01–0.03 | 0.05–0.12 | critical |
| 40 km/h | 2.0 s | 10.62 m | 1.068 s | 24.7 | 0.00 | 0.00 | 0.00–0.01 | critical (edge) |
| 50 km/h | 1.4 s | 15.69 m | 0.254 s | 0.3 | 0.53–0.54 | 0.64–0.89 | 0.73–0.93 | infeasible |
| 50 km/h | 1.6 s | 15.69 m | 0.460 s | 6.4 | 0.00 | 0.04–0.14 | 0.13–0.30 | critical |
| 50 km/h | 2.0 s | 15.69 m | 0.947 s | 21.1 | 0.00 | 0.00 | 0.01–0.02 | critical (edge) |

Ranges are the theory's bracket (parallel – serial combination of confirmation and the
tracker's verdict, [theory §5](02_theory.md#5-the-decision-delay)); the recalls
`p = 1 − MR⁻²(heavy)` are an illustration, replaced by measured per-frame recall in Phase 3.

## 4. What the experiment can and cannot show

It can show

* whether detection differences on rendered frames change decision delays, separations and
  contacts, for a fixed and documented controller, with paired statistics
  ([statistics](03_statistics.md));
* that the device's timing, re-applied on the simulation clock, is or is not visible at the
  vehicle level (lockstep with declared, measured or deployment latency);
* how one VE2302 serves several cameras (aligned, staggered, prioritised) and what a frame
  costs in energy at the operating points.

It cannot show

* road safety: rendered streets are not camera images, and the comparators are compared only
  with each other on identical frames;
* the manuscript's accuracy figures: CrowdHuman statistics do not transfer to rendered
  pedestrians — the HIL measures rendered-domain recall per comparator instead;
* a latency effect below the control tick from vehicle outcomes: 0.297 ms would need about
  28,000 paired episodes ([statistics §5](03_statistics.md#5-what-the-vehicle-loop-cannot-resolve));
  it is a device-boundary quantity, measured by traces.

## 5. The instrument in four rules

1. **The same controller for every detector** — tracker, 2-of-3 confirmation (latched),
   corridor test, jerk-limited braking held through dropouts; its ceiling is the oracle.
2. **Lockstep removes the bench** — the world advances only when every frame is resolved;
   latency is re-applied on the simulation clock, so a CPU detector and the VE2302 are
   compared at the latency they would have on the vehicle.
3. **Truth never reaches the control path** — bounding-box cameras and poses go to the
   recorder and the labelled oracle only.
4. **Paired episodes** — same scenario, seed and camera phase for every comparator; the
   statistics are paired.

Read next: the [theory](02_theory.md) behind every number above, the
[statistics](03_statistics.md) that decide a comparison, and the
[visual tour](09_visual_tour.md) that runs it.
