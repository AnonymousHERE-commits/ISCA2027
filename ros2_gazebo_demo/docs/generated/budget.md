# Generated budget tables

`python3 -m splicev_hil budget` (inputs: manuscript values in `splicev_hil.manuscript`; model quantities, not measurements)

## Ingress (raw RGB8 640x640 at 30 frames/s per camera)

| cameras | payload Mb/s | util 1G | util 2.5G | util 10G | serialise ms/frame (1G / 2.5G / 10G) |
|---|---|---|---|---|---|
| 1 | 294.912 | 0.295 | 0.118 | 0.029 | 9.8304 / 3.9322 / 0.9830 |
| 3 | 884.736 | 0.885 | 0.354 | 0.088 | 9.8304 / 3.9322 / 0.9830 |
| 9 | 2654.208 | 2.654 | 1.062 | 0.265 | 9.8304 / 3.9322 / 0.9830 |

## Device (array service A per frame)

| cameras | utilisation | aligned completion ms | fits |
|---|---|---|---|
| 1 | 0.075 | 2.499 | yes |
| 2 | 0.150 | 4.998 | yes |
| 3 | 0.225 | 7.497 | yes |
| 4 | 0.300 | 9.996 | yes |
| 5 | 0.375 | 12.495 | yes |
| 6 | 0.450 | 14.994 | yes |
| 7 | 0.525 | 17.493 | yes |
| 8 | 0.600 | 19.992 | yes |
| 9 | 0.675 | 22.491 | yes |
| 10 | 0.750 | 24.990 | yes |
| 11 | 0.825 | 27.489 | yes |
| 12 | 0.900 | 29.988 | yes |
| 13 | 0.975 | 32.487 | yes |

## Energy per frame, E(R) = 1000 P_idle / R + E_dyn

| cameras | R (fr/s) | mJ/frame | idle share |
|---|---|---|---|
| 1 | 30 | 254.42 | 0.917 |
| 2 | 60 | 137.76 | 0.847 |
| 3 | 90 | 98.87 | 0.787 |
| 4 | 120 | 79.42 | 0.734 |
| 5 | 150 | 67.76 | 0.689 |
| 6 | 180 | 59.98 | 0.648 |
| 7 | 210 | 54.42 | 0.612 |
| 8 | 240 | 50.26 | 0.580 |
| 9 | 270 | 47.02 | 0.551 |

## Single-camera capture-to-result budget (ms)

| path | components | total |
|---|---|---|
| deployment | preprocess_ms 0.000, device_ms 2.532, host_ms 0.500 | 3.032 |
| hil | render_ms 0.000, uplink_ms 9.830, preprocess_ms 0.000, device_ms 2.532, downlink_ms 0.050, host_ms 0.500 | 12.912 |

