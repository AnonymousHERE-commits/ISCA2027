# Examples

Ten scripts that walk from the board's millisecond to the vehicle's metre. Each is
ROS-free, runs in seconds to a minute on any machine with Python ≥ 3.10, numpy and matplotlib,
writes its figure **and the table of the plotted values** (CSV) to
`docs/figures/examples/`, and prints the numbers it reports.

```bash
pip install numpy matplotlib pillow pyyaml
python3 examples/03_decision_budget.py            # one example, full resolution
python3 examples/03_decision_budget.py --quick    # fewer samples (what the smoke tests run)
make examples                                     # all of them
make smoke                                        # pytest -m smoke: every example in quick mode
```

| # | script | question | uses |
|---|---|---|---|
| 01 | [`01_board_loopback.py`](01_board_loopback.py) | Where do the milliseconds of one frame go? | board service + mock runner over TCP |
| 02 | [`02_scenario_anatomy.py`](02_scenario_anatomy.py) | What does the occluded crossing look like — from above, on the clock, through the camera? | scenario generator, `theory.emergence`, kinematic truth |
| 03 | [`03_decision_budget.py`](03_decision_budget.py) | When can a detector change the outcome at all? | `theory.critical_delay`, `Pipeline`, kinematic calibration |
| 04 | [`04_confirmation.py`](04_confirmation.py) | How does per-frame recall become a delay, and a delay metres? | `theory.confirmation_pmf` |
| 05 | [`05_closed_loop.py`](05_closed_loop.py) | Does the theory predict the closed loop? | kinematic closed loop, 40 paired episodes, McNemar |
| 06 | [`06_multicamera.py`](06_multicamera.py) | What happens with nine cameras on one VE2302? | `theory.camera_responses` |
| 07 | [`07_energy.py`](07_energy.py) | How much of a frame's energy is idle, and how thin is the 5 % margin? | `theory.energy_*` |
| 08 | [`08_power.py`](08_power.py) | How many paired episodes does a comparison need? | `evaluation.power` |
| 09 | [`09_gazebo_tour.py`](09_gazebo_tour.py) | What did the vehicle do in the recorded Gazebo episodes? | recorded runs in `data/gazebo_demo/`, the evaluator |
| 10 | [`10_crowded_scenes.py`](10_crowded_scenes.py) | What do the crowded, intertwined crossings add — in view, in occlusion, in the budget? | `crowd_crossing` worlds, kinematic truth, `theory.critical_delay_hazards` |

## Gallery

**01 — the device interval is one stage of the response.**
![01](../docs/figures/examples/01_board_loopback.png)

**02 — the occluded crossing: top view at emergence, the clock, the camera.**
![02](../docs/figures/examples/02_scenario_anatomy.png)

**03 — regimes over speed and time-to-crossing; contact probability at 40 km/h.**
![03](../docs/figures/examples/03_decision_budget.png)

**04 — confirmation arithmetic and what each effect is worth.**
![04](../docs/figures/examples/04_confirmation.png)

**05 — the kinematic closed loop inside the theory's bracket.**
![05](../docs/figures/examples/05_closed_loop.png)

![05 animation](../docs/figures/examples/05_closed_loop.gif)

**06 — nine cameras: aligned triggers queue, staggered triggers do not.**
![06](../docs/figures/examples/06_multicamera.png)

**07 — energy per frame and the energy margin.**
![07](../docs/figures/examples/07_energy.png)

**08 — sample sizes for the paired comparison.**
![08](../docs/figures/examples/08_power.png)

**09 — two recorded Gazebo episodes, re-evaluated.**
![09](../docs/figures/examples/09_gazebo_tour.png)

**10 — crowded crossings: who walks where, the crowd over time, and the pedestrian that sets the budget.**
![10](../docs/figures/examples/10_crowded_scenes.png)

## Conventions

* Values from the manuscript keep their meaning (e.g. 2.499 ms is the array service interval;
  2.532 ms the capped-frame latency). Values marked *illustrative* (the recall bridge
  `p = 1 − MR⁻²`, constant-recall stand-ins) are inputs to the models, not estimates of any
  detector.
* Colours follow one validated palette (`splicev_hil/plotting.py`); a detector keeps its colour
  across figures (YOLO26-S blue, SPLICE-V orange, perfect/oracle green); regimes use the status
  colours, always with a text label.
