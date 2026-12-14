# Run dpub

* scenario `15d61c55bb73` (occluded_crossing), comparator **dpub-yolo26s-cpu**, mode gazebo-lockstep
* factors: `{"distractors": 2, "ego_speed_kmh": 40, "jitter": true, "lighting": "noon", "occluder": "van", "overlap": "heavy", "ped_asset": "actor", "ped_speed_mps": 1.4, "ttc_s": 1.6}`

## Primary pedestrian

| event | value |
|---|---|
| trigger_s | 11.071 |
| first_visible_s | 11.757 |
| first_detected_s | 11.924 |
| first_reliable_s | 11.957 |
| reliable_available_s | 11.957 |
| detection_delay_s | 0.200 |
| decision_delay_s | 0.200 |
| gap_at_reliable_m | 15.752 |
| brake_onset_s | 12.130 |
| gap_at_brake_m | 13.829 |
| min_separation_m | 0.598 |
| collision | False |
| impact_speed_mps | 0.000 |

False brakes: 0; MRM entries: 1

## Perception path

* offered 493, coverage 1.000, drop rate 0.000, fault rate 0.000

| interval (ms) | n | p50 | p95 | p99 | max |
|---|---|---|---|---|---|
| host_callback_result | 493 | 745.186 | 940.641 | 998.284 | 3028.463 |
| host_infer | 493 | 735.999 | 930.755 | 978.967 | 3024.599 |
| sim_resolution | 493 | 0.000 | 0.000 | 0.000 | 34.000 |
| usable | 493 | 0.000 | 0.000 | 0.000 | 34.000 |
| stage:preprocess | 493 | 4.979 | 9.368 | 12.110 | 37.104 |
| stage:inference | 493 | 726.098 | 921.283 | 964.974 | 1078.808 |
| stage:postprocess | 493 | 1.358 | 3.654 | 5.074 | 6.419 |
| observation age at control | 819 | 20.000 | 33.000 | 80.000 | 133.000 |

## Detection on this run's frames

| coverage | frames | AP50 | MR-2 | recall heavy | recall all |
|---|---|---|---|---|---|
| completed | 492 | 0.091 | 0.913 | 0.221 | 0.168 |
| offered | 492 | 0.091 | 0.913 | 0.221 | 0.168 |
