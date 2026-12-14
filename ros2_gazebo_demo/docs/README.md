# Documentation

Three parts: why the experiment exists and what it can show, the system that runs it, and how to
run it. The demonstration's own guide is [../README.md](../README.md); the SPLICE-V manuscript and
implementation are the artifact around this folder ([../../README.md](../../README.md)).

## I. The idea

| | document | in one line |
|---|---|---|
| 01 | [The core idea](01_core_idea.md) | the chain detector → decision delay → stopping margin → outcome; what each SPLICE-V property is worth on the road; the regimes in which a detector can matter |
| 02 | [Theory](02_theory.md) | closed forms for braking, the critical delay, visibility, k-of-n confirmation, the decision delay and its bracket, multi-camera queueing and energy — each with its test |
| 03 | [Statistics](03_statistics.md) | paired design, exact McNemar, bootstrap, non-inferiority and equivalence, power and sample sizes, what the vehicle loop cannot resolve |

## II. The system

| | document | in one line |
|---|---|---|
| 04 | [Architecture](04_architecture.md) | packages, nodes, topics, the frame's path and the run directory |
| 05 | [Measurement boundaries](05_measurement_boundaries.md) | B1–B4, one clock per duration, latency injection (none, measured, deployment, declared) |
| 06 | [Gazebo Harmonic and Ogre2](06_gazebo_ogre2.md) | worlds from scenario specifications, cameras and truth, the three Gazebo systems, lockstep |
| 07 | [The VE2302 board service](07_versal_board_service.md) | protocol, admission, runners (mock, YOLO26 on the A72 cores or the NPU, conformance slice, SPLICE-V), timing and power windows; the board guide is [versal/README.md](../versal/README.md) |

## III. Running it

| | document | in one line |
|---|---|---|
| 08 | [Experiment plan](08_experiment_plan.md) | comparators, phases P1–P6, validation tests, the Phase 5 design, hypotheses, threats to validity |
| 09 | [Visual tour](09_visual_tour.md) | step by step from `make test` to a rendered, evaluated episode — with what you should see |
| 10 | [Runbook](10_runbook.md) | machines, setup, scenario grids, the board, campaigns, troubleshooting |
| 11 | [Utilization and budgets](11_utilization_budget.md) | ingress, device and energy budgets for one to nine cameras |

Generated tables: [budget](generated/budget.md), [load](generated/load.md). Figures: [examples](../examples/README.md) and
[Gazebo renders](figures/gazebo/SOURCE.md).

## Reading paths

* **The argument in twenty minutes:** 01 → 02 §1–§5 → 09 part A.
* **Running episodes:** 09 → 10 → 08.
* **Extending the system** (a new detector, scenario family or board runner): 04 → 05 → 06/07.
