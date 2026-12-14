# Results, operating points and figure provenance

[Documentation index](README.md) · [Manuscript](../paper/SPLICE-V.pdf) · [Machine-readable data](../paper/metrics.json)

The plots on this page reproduce values from the included manuscript. Each data series in `paper/metrics.json` records its page, table or section and its measurement domain. The plots are a presentation of those results; regenerating a plot performs no detector training, FPGA measurement or power measurement.

## Nominal comparison on the same array

At 640 × 640, batch one and the nominal core rates, Table 3 reports the following. The timing boundary is preprocessed input in DDR to decoded candidates in DDR; energy is per completed frame at the stated offered load. AP is COCO AP, and MR⁻² is the CrowdHuman log-average miss rate, for which lower is better.

| Configuration | Cap, ms | CrowdHuman p50 / p99, ms | COCO p50 / p99, ms | Knee, frames/s | Energy at 270 frames/s, mJ |
|---|---:|---:|---:|---:|---:|
| Native YOLO26-S int8 | 2.515 | 2.515 / 2.515 | 2.515 / 2.515 | 402.9 | 46.38 |
| Conventional L0 | 3.365 | 2.917 / 3.104 | 2.880 / 2.959 | 300.1 | 49.76 |
| Matched heads (a′), interleaved | 2.828 | 2.634 / 2.828 | 2.583 / 2.690 | 401.3 | 46.96 |
| SPLICE-V split readout (e) | 2.532 | 2.516 / 2.532 | 2.511 / 2.520 | 400.2 | 47.02 |

![Nominal performance and quality](figures/paper-performance.svg)

**Interpretation.** The split reduces isolated-frame latency and resident memory relative to the matched-head interleaved control while achieving similar throughput and energy. Relative to L0, capped-frame latency decreases by 24.8%. The paper computes the matched-head improvement from unrounded values: 0.297 ms, or 10.5%; subtracting the rounded table entries gives 0.296 ms. The primary comparison keeps skipping disabled. [Paper, Tables 3–4 and Figure 4.]

The AP/MR⁻² values attached to board rows come from **M4 integer-reference evaluation**. M5 separately establishes implementation conformance. This distinction explains how quality and hardware execution are connected without treating them as the same experiment.

## Two operating points

| Operating point | CrowdHuman median | Energy at 270 frames/s | Definition |
|---|---:|---:|---|
| Nominal, s = 1 | 2.516 ms | 47.02 mJ | Table 3 board timing and operating-point accounting. |
| Deployment threshold, s = 0.858 | 2.92 ms | 48.9 mJ | Section 4/Figure 5 sensitivity analysis; all core-class rates scaled, transfer/PL/barrier budgets fixed, added array time charged at 4.6 W stall power. |

The abstract uses the second row. The capped nominal value is 2.532 ms. These are different operating conditions with different statistics, so captions retain both the operating point and the meaning of latency.

## Energy and camera load

The manuscript uses

$$
E_{\mathrm{mJ}}(R)=\frac{1000P_{\mathrm{idle}}}{R}+E_{\mathrm{dynamic,mJ}}.
$$

At the shared 7 W idle floor, the SPLICE-V dynamic term is 21.09 mJ, versus 20.45 mJ for the native detector. This gives approximately 47.02 mJ/frame at 270 frames/s and 254.43 mJ/frame at 30 frames/s. The much larger low-load figure reflects amortization of idle power across fewer frames. The dynamic increase is 3.1%; total-energy comparisons must use the same offered load and power boundary. [Paper, Section 4, Table 5 and Figure 5(d).]

## Communication follows the representation

![Fragment-state versus cell-tensor boundary traffic](figures/paper-communication.svg)

The paper's boundary ledger totals 478 KB/frame from AIE to PL and 57 KB/frame back to AIE. Relative to 3.20 MB/frame for the cell-tensor alternative, 0.535 MB/frame corresponds to a **5.98× ratio** or **83.3% reduction**. These are calculated architectural data volumes in decimal units. They describe the AIE/PL boundary, independently of ROS 2 network messages or GUI frame rate. [Paper, Figure 3 and Section 3.]

## Resource and memory budgets

![Resource allocation and upper-bound budgets](figures/paper-resources.svg)

Table 9 distinguishes concrete allocations and placement figures from resource upper bounds. The plot retains the ≤ symbols and hatching for LUT, FF, BRAM36 and URAM budgets.

| Resource | Paper value | Capacity |
|---|---:|---:|
| DSP58 | 104 | 464 |
| LUT | ≤66,000 | 150,000 |
| FF | ≤94,000 | 300,000 |
| BRAM36 | ≤108 | 155 |
| URAM | ≤46 | 155 |
| Resident memory tiles | 7.445 MB | 8.913 MB |
| Largest memory-tile load | 0.439 MB | 0.524 MB |
| Program per worker | 15.6 KiB | 16 KiB |

The matched-head interleaved control uses 8.61 MB. Its extra resident frame explains why similar throughput does not imply the same on-chip capacity margin. [Paper, Tables 4 and 9.]

## Capped-work service ledger

![Operator-class service contributions](figures/paper-service.svg)

Table 8 models service time using each operator's work, native peak and calibrated kernel efficiency. Convolution contributes 2.0793 ms, approximately 83% of array service. The twelve printed entries are grouped into ten chart categories by combining membership with extension and by combining the two barrier entries; no contribution is removed.

The printed values sum to **2.49906 ms**. Adding the **0.03250 ms** decode tail gives **2.53156 ms**, consistent with **2.532 ms** at the published precision. PL joins overlap useful AIE work in this operating regime; adding their complete durations to this sum would count hidden work again. [Paper, Equation (9) and Table 8.]

## Regenerate and audit

```bash
python3 -m pip install -r requirements-figures.txt
python3 tools/render_paper_figures.py
make audit
```

The current-paper audit checks source identity and numerical relationships at the precision of the printed data. Its output is [evidence/audit/paper_numbers.json](../evidence/audit/paper_numbers.json). The earlier contract-seed audit remains separately available through `make audit-contract`.

The manuscript's M1–M7 runs, paired statistical tests and source labels retain their original meaning. A plotted aggregate does not add a new per-seed distribution or a new board trace.
