# Device utilization and budgets for the vehicle

All numbers here are computed from manuscript values by `splicev-hil budget` and
`splicev-hil load` ([`generated/budget.md`](generated/budget.md),
[`generated/load.md`](generated/load.md)). They are model quantities for planning; the
board measurements of Phases 4 and 6 replace them.

## The array over one camera period

| cameras at 30 fr/s | array busy (A = 2.499 ms) | aligned last completion | idle share of energy |
|---|---|---|---|
| 1 | 7.5 % | 2.499 ms | 0.917 |
| 3 | 22.5 % | 7.497 ms | 0.787 |
| 6 | 45.0 % | 14.994 ms | 0.648 |
| 9 | 67.5 % | 22.491 ms | 0.551 |
| 13 | 97.5 % | 32.487 ms | — |

Thirteen aligned cameras fit the 33.3 ms period on paper, with no margin for jitter,
preprocessing or a second model.

## Energy per frame

`E(R) = 1000 · 7.0 W / R + 21.09 mJ`: 254.42 mJ at one camera, 47.02 mJ at nine. Idle power
is the dominant term throughout the target regime; the dynamic-energy difference between
SPLICE-V and the native detector (0.64 mJ) is 0.25 % of the one-camera total.

Levers that act on the dominant term (none is in the manuscript):

* clock or power gating of the AIE columns and PL lanes between frames (race to idle);
* lowering the PL lane count per frame when linkage is hidden (the manuscript already selects
  the lowest-energy feasible lane count per frame);
* serving more work per period on the same idle floor: more cameras, a second model, larger
  inputs.

## Headroom a vehicle can use

| resource | manuscript budget | headroom | vehicle use |
|---|---|---|---|
| array time | 67.5 % at nine cameras | 32.5 % | a second network (drivable area, traffic lights), a tracker head, or 672² inputs (2.783 ms) |
| memory tiles | 7.445 / 8.913 MB | 1.47 MB | second model's activations (one resident SPLICE-V frame) |
| DSP58 | 104 / 464 | 360 | camera preprocessing in PL (resize, colour conversion), sensor-fusion arithmetic |
| LUT / FF | ≤ 66k / ≤ 94k of 150k / 300k | ≥ 84k / ≥ 206k | MIPI/GMSL camera ingest, timestamping, a hardware admission scheduler |
| PS | two Cortex-A72 outside the frame path | — | ROS 2 bridge on the board, logging |
| RPU | two Cortex-R5F (not used by the manuscript) | — | safety monitor, watchdog, camera admission policy with bounded latency |

## Transport on the bench

| link | serialise one RGB8 640×640 frame | cameras before saturation |
|---|---|---|
| 1 GbE | 9.8304 ms | 3 (4 saturate: 1.18 Gb/s offered) |
| 2.5 GbE | 3.9322 ms | 8 |
| 10 GbE | 0.9830 ms | > 9 |

At 1 GbE the bench's uplink is about four times the device interval, which is why the
primary Phase 5 timing mode is lockstep with deployment-equivalent latency, and why Phase 6
reports board-side intervals.

## Capture-to-result budget for one camera (model)

| path | components | total |
|---|---|---|
| deployment (camera on the board) | preprocessing 0, device 2.532 ms, host 0.5 ms | 3.032 ms |
| this bench at 1 GbE | uplink 9.830, device 2.532, downlink 0.05, host 0.5 ms | 12.912 ms |

Rendering time is excluded in both (lockstep runs remove it; realtime runs measure it as part
of B4).
