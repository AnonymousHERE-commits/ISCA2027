# `crowd_intertwined` rendered in Gazebo

Rendered and recorded by the `demo` workflow (run 44575843464, commit `379e8e0`) on a GitHub-hosted runner: ROS 2 Jazzy, Gazebo Harmonic 8 with the Ogre2 engine, software rendering (Mesa llvmpipe), lockstep episodes. Each run is one episode; the numbers below are that episode's.

## oracle (ground truth)

### Run oracle

* scenario `f9685f8d635f` (crowd_crossing), comparator **oracle-perfect**, mode gazebo-lockstep
* factors: `{"counter": 4, "ego_speed_kmh": 30.0, "far_parked": 2, "group": 6, "jitter": true, "lighting": "noon", "parked": 4, "ped_asset": "actor", "ped_speed_mps": 1.4, "poles": 3, "spacing": "tight", "standing": 4, "ttc_s": 2.0, "walkers": 6}`

#### Primary pedestrian

| event | value |
|---|---|
| trigger_s | 12.661 |
| first_visible_s | 13.057 |
| first_detected_s | 13.057 |
| first_reliable_s | 13.090 |
| reliable_available_s | 13.090 |
| detection_delay_s | 0.033 |
| decision_delay_s | 0.033 |
| gap_at_reliable_m | 20.205 |
| brake_onset_s | 13.570 |
| gap_at_brake_m | 16.205 |
| min_separation_m | 5.668 |
| collision | False |
| impact_speed_mps | 0.000 |

False brakes: 0; MRM entries: 0

#### Perception path

* offered 742, coverage 1.000, drop rate 0.000, fault rate 0.000

| interval (ms) | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| host_callback_result | 742 | 183.927 | 325.309 | 341.764 | 729.231 |
| host_infer | 742 | 0.774 | 1.812 | 2.293 | 3.673 |
| sim_resolution | 742 | 0.000 | 0.000 | 0.000 | 2.000 |
| usable | 742 | 0.000 | 0.000 | 0.000 | 2.000 |
| observation age at control | 1235 | 20.000 | 33.000 | 33.000 | 33.000 |

#### Detection on this run's frames

| coverage | frames | AP50 | MR-2 | recall heavy | recall all |
|---|---|---|---|---|---|
| completed | 742 | 0.950 | 0.045 | 0.891 | 0.955 |
| offered | 742 | 0.950 | 0.045 | 0.891 | 0.955 |

## YOLO26-S, published weights, CPU

### Run dpub

* scenario `f9685f8d635f` (crowd_crossing), comparator **dpub-yolo26s-cpu**, mode gazebo-lockstep
* factors: `{"counter": 4, "ego_speed_kmh": 30.0, "far_parked": 2, "group": 6, "jitter": true, "lighting": "noon", "parked": 4, "ped_asset": "actor", "ped_speed_mps": 1.4, "poles": 3, "spacing": "tight", "standing": 4, "ttc_s": 2.0, "walkers": 6}`

#### Primary pedestrian

| event | value |
|---|---|
| trigger_s | 12.681 |
| first_visible_s | 13.057 |
| first_detected_s | 13.190 |
| first_reliable_s | 13.224 |
| reliable_available_s | 13.227 |
| detection_delay_s | 0.167 |
| decision_delay_s | 0.170 |
| gap_at_reliable_m | 19.256 |
| brake_onset_s | 13.430 |
| gap_at_brake_m | 17.539 |
| min_separation_m | 6.473 |
| collision | False |
| impact_speed_mps | 0.000 |

False brakes: 0; MRM entries: 1

#### Perception path

* offered 742, coverage 1.000, drop rate 0.000, fault rate 0.000

| interval (ms) | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| host_callback_result | 742 | 330.517 | 444.416 | 499.166 | 1476.320 |
| host_infer | 742 | 326.874 | 441.959 | 495.845 | 1472.739 |
| sim_resolution | 742 | 0.000 | 0.000 | 0.000 | 20.000 |
| usable | 742 | 2.515 | 2.515 | 2.515 | 20.000 |
| stage:preprocess | 742 | 3.423 | 14.590 | 20.443 | 25.050 |
| stage:inference | 742 | 320.245 | 434.216 | 483.014 | 544.006 |
| stage:postprocess | 742 | 1.256 | 3.963 | 7.082 | 13.332 |
| observation age at control | 1234 | 20.000 | 46.000 | 166.000 | 233.000 |

#### Detection on this run's frames

| coverage | frames | AP50 | MR-2 | recall heavy | recall all |
|---|---|---|---|---|---|
| completed | 742 | 0.239 | 0.900 | 0.206 | 0.350 |
| offered | 742 | 0.239 | 0.900 | 0.206 | 0.350 |
