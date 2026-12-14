# Run oracle

* scenario `15d61c55bb73` (occluded_crossing), comparator **oracle-perfect**, mode gazebo-lockstep
* factors: `{"distractors": 2, "ego_speed_kmh": 40, "jitter": true, "lighting": "noon", "occluder": "van", "overlap": "heavy", "ped_asset": "actor", "ped_speed_mps": 1.4, "ttc_s": 1.6}`

## Primary pedestrian

| event | value |
|---|---|
| trigger_s | 11.051 |
| first_visible_s | 11.724 |
| first_detected_s | 11.724 |
| first_reliable_s | 11.757 |
| reliable_available_s | 11.757 |
| detection_delay_s | 0.033 |
| decision_delay_s | 0.033 |
| gap_at_reliable_m | 17.751 |
| brake_onset_s | 12.010 |
| gap_at_brake_m | 14.940 |
| min_separation_m | 0.900 |
| collision | False |
| impact_speed_mps | 0.000 |

False brakes: 0; MRM entries: 0

## Perception path

* offered 493, coverage 1.000, drop rate 0.000, fault rate 0.000

| interval (ms) | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| host_callback_result | 493 | 276.013 | 539.684 | 582.128 | 890.538 |
| host_infer | 493 | 0.363 | 0.731 | 2.044 | 2.602 |
| sim_resolution | 493 | 0.000 | 0.000 | 0.000 | 1.000 |
| usable | 493 | 0.000 | 0.000 | 0.000 | 1.000 |
| observation age at control | 820 | 20.000 | 33.000 | 33.000 | 53.000 |

## Detection on this run's frames

| coverage | frames | AP50 | MR-2 | recall heavy | recall all |
|---|---|---|---|---|---|
| completed | 493 | 0.980 | 0.016 | 0.943 | 0.984 |
| offered | 493 | 0.980 | 0.016 | 0.943 | 0.984 |
