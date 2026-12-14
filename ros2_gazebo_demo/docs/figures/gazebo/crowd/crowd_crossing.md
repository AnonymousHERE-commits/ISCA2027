# `crowd_crossing` rendered in Gazebo

Rendered and recorded by the `demo` workflow (run 44575848421, commit `379e8e0`) on a GitHub-hosted runner: ROS 2 Jazzy, Gazebo Harmonic 8 with the Ogre2 engine, software rendering (Mesa llvmpipe), lockstep episodes. Each run is one episode; the numbers below are that episode's.

## oracle (ground truth)

### Run oracle

* scenario `2887ac72f5ec` (crowd_crossing), comparator **oracle-perfect**, mode gazebo-lockstep
* factors: `{"counter": 2, "ego_speed_kmh": 30.0, "far_parked": 2, "group": 4, "jitter": true, "lighting": "noon", "parked": 3, "ped_asset": "actor", "ped_speed_mps": 1.4, "poles": 3, "spacing": "tight", "standing": 3, "ttc_s": 2.0, "walkers": 4}`

#### Primary pedestrian

| event | value |
|---|---|
| trigger_s | 12.661 |
| first_visible_s | 12.924 |
| first_detected_s | 12.924 |
| first_reliable_s | 12.957 |
| reliable_available_s | 12.957 |
| detection_delay_s | 0.033 |
| decision_delay_s | 0.033 |
| gap_at_reliable_m | 18.449 |
| brake_onset_s | 13.210 |
| gap_at_brake_m | 16.340 |
| min_separation_m | 4.203 |
| collision | False |
| impact_speed_mps | 0.000 |

False brakes: 0; MRM entries: 0

#### Perception path

* offered 712, coverage 1.000, drop rate 0.000, fault rate 0.000

| interval (ms) | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| host_callback_result | 712 | 193.602 | 346.725 | 376.375 | 753.669 |
| host_infer | 712 | 0.616 | 1.523 | 2.319 | 3.569 |
| sim_resolution | 712 | 0.000 | 0.000 | 0.000 | 1.000 |
| usable | 712 | 0.000 | 0.000 | 0.000 | 1.000 |
| observation age at control | 1185 | 20.000 | 33.000 | 33.000 | 33.000 |

#### Detection on this run's frames

| coverage | frames | AP50 | MR-2 | recall heavy | recall all |
|---|---|---|---|---|---|
| completed | 712 | 0.941 | 0.056 | 0.854 | 0.944 |
| offered | 712 | 0.941 | 0.056 | 0.854 | 0.944 |

## YOLO26-S, published weights, CPU

### Run dpub

* scenario `2887ac72f5ec` (crowd_crossing), comparator **dpub-yolo26s-cpu**, mode gazebo-lockstep
* factors: `{"counter": 2, "ego_speed_kmh": 30.0, "far_parked": 2, "group": 4, "jitter": true, "lighting": "noon", "parked": 3, "ped_asset": "actor", "ped_speed_mps": 1.4, "poles": 3, "spacing": "tight", "standing": 3, "ttc_s": 2.0, "walkers": 4}`

#### Primary pedestrian

| event | value |
|---|---|
| trigger_s | 12.681 |
| first_visible_s | 12.924 |
| first_detected_s | 13.057 |
| first_reliable_s | 13.090 |
| reliable_available_s | 13.093 |
| detection_delay_s | 0.166 |
| decision_delay_s | 0.169 |
| gap_at_reliable_m | 17.507 |
| brake_onset_s | 13.410 |
| gap_at_brake_m | 14.840 |
| min_separation_m | 3.614 |
| collision | False |
| impact_speed_mps | 0.000 |

False brakes: 0; MRM entries: 1

#### Perception path

* offered 712, coverage 1.000, drop rate 0.000, fault rate 0.000

| interval (ms) | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| host_callback_result | 712 | 429.500 | 578.213 | 624.962 | 1946.362 |
| host_infer | 712 | 424.877 | 574.388 | 621.259 | 1939.741 |
| sim_resolution | 712 | 0.000 | 0.000 | 0.000 | 20.000 |
| usable | 712 | 2.515 | 2.515 | 2.515 | 20.000 |
| stage:preprocess | 712 | 3.090 | 17.131 | 23.728 | 29.395 |
| stage:inference | 712 | 414.052 | 559.618 | 606.595 | 633.219 |
| stage:postprocess | 712 | 1.168 | 3.282 | 6.963 | 16.568 |
| observation age at control | 1184 | 20.000 | 58.950 | 133.000 | 193.000 |

#### Detection on this run's frames

| coverage | frames | AP50 | MR-2 | recall heavy | recall all |
|---|---|---|---|---|---|
| completed | 712 | 0.176 | 0.896 | 0.161 | 0.270 |
| offered | 712 | 0.176 | 0.896 | 0.161 | 0.270 |
