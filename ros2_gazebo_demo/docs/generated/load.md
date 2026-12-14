# Generated multi-camera load tables

Discrete-event model of one VE2302 serving N cameras at 30 frames/s (`python3 -m splicev_hil load --markdown`).
Service A = 2.499 ms per frame (the manuscript's model value); latency is arrival-to-completion on the
device side (plus the serialisation of a raw RGB8 640x640 frame when the uplink term is non-zero: 9.8304 ms at 1 GbE).
These are model quantities for planning, not measurements.

## aligned cameras, uplink 0 ms per frame, FIFO

| cameras | device util. | link util. | front camera p99 ms | worst camera p99 ms | drops | last completion in period ms |
|---|---|---|---|---|---|---|
| 1 | 0.075 | 0.000 | 2.499 | 2.499 | 0 | 2.499 |
| 3 | 0.225 | 0.000 | 2.499 | 7.497 | 0 | 7.497 |
| 4 | 0.300 | 0.000 | 2.499 | 9.996 | 0 | 9.996 |
| 6 | 0.450 | 0.000 | 2.499 | 14.994 | 0 | 14.994 |
| 9 | 0.675 | 0.000 | 2.499 | 22.491 | 0 | 22.491 |

## aligned cameras, uplink 9.8304 ms per frame, FIFO

| cameras | device util. | link util. | front camera p99 ms | worst camera p99 ms | drops | last completion in period ms |
|---|---|---|---|---|---|---|
| 1 | 0.075 | 0.295 | 12.329 | 12.329 | 0 | 12.329 |
| 3 | 0.225 | 0.885 | 12.329 | 31.990 | 0 | 31.990 |
| 4 | 0.254 | 1.001 | 22.024 | 45.593 | 182 | 45.631 |
| 6 | 0.255 | 1.003 | 22.024 | 62.840 | 780 | 62.840 |
| 9 | 0.256 | 1.006 | 22.024 | 92.332 | 1677 | 92.332 |

## staggered cameras, uplink 0 ms per frame, FIFO

| cameras | device util. | link util. | front camera p99 ms | worst camera p99 ms | drops | last completion in period ms |
|---|---|---|---|---|---|---|
| 1 | 0.075 | 0.000 | 2.499 | 2.499 | 0 | - |
| 3 | 0.225 | 0.000 | 2.499 | 2.499 | 0 | - |
| 4 | 0.300 | 0.000 | 2.499 | 2.499 | 0 | - |
| 6 | 0.450 | 0.000 | 2.499 | 2.499 | 0 | - |
| 9 | 0.675 | 0.000 | 2.499 | 2.499 | 0 | - |

## staggered cameras, uplink 9.8304 ms per frame, FIFO

| cameras | device util. | link util. | front camera p99 ms | worst camera p99 ms | drops | last completion in period ms |
|---|---|---|---|---|---|---|
| 1 | 0.075 | 0.295 | 12.329 | 12.329 | 0 | - |
| 3 | 0.225 | 0.885 | 12.329 | 12.329 | 0 | - |
| 4 | 0.255 | 1.004 | 45.545 | 45.603 | 179 | - |
| 6 | 0.256 | 1.006 | 45.576 | 45.629 | 777 | - |
| 9 | 0.256 | 1.009 | 45.595 | 45.631 | 1674 | - |

## aligned cameras, no uplink, priority admission (front camera ranked first)

| cameras | device util. | link util. | front camera p99 ms | worst camera p99 ms | drops | last completion in period ms |
|---|---|---|---|---|---|---|
| 1 | 0.075 | 0.000 | 2.499 | 2.499 | 0 | 2.499 |
| 3 | 0.225 | 0.000 | 2.499 | 7.497 | 0 | 7.497 |
| 6 | 0.450 | 0.000 | 2.499 | 14.994 | 0 | 14.994 |
| 9 | 0.675 | 0.000 | 2.499 | 22.491 | 0 | 22.491 |
