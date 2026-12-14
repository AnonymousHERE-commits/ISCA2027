# Provenance of the Gazebo figures

Rendered and recorded on 2026-11-18 by the demonstration's continuous-integration workflow on a GitHub-hosted runner: ROS 2 Jazzy, Gazebo Harmonic 8 with the Ogre2 engine, software rendering (Mesa llvmpipe), lockstep episodes of the `crossing_demo` world (40 km/h, TTC 1.6 s, two overlapping pedestrians behind a van, noon).

| run | detector | latency mode |
|---|---|---|
| `oracle` | ground truth through the oracle backend (`oracle_perfect.yaml`) | deployment (declared service) |
| `dpub` | YOLO26-S, published weights `yolo26s.pt`, ultralytics on the CPU | declared 2.515 ms |

Each run is **one episode**: the images illustrate the loop, and the numbers in the visual tour are that episode's, not estimates of a detector's behaviour.  The streams are in `examples/data/gazebo_demo/`; `examples/09_gazebo_tour.py` re-evaluates them with the repository's evaluator.
