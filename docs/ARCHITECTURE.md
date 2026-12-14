# Architecture: representation determines the hardware partition

[Documentation index](README.md) · [Manuscript](../paper/SPLICE-V.pdf) · [Source-profile mapping](STATUS.md)

SPLICE-V is a heterogeneous architecture for the SPLICE graph-wavelet detector. Its organization follows two properties of the representation: local cell detail is valuable to spatial consumers, while long-range corrections can be expressed through compact fragment state. The design assigns regular matrix and stencil work to the AI Engine array and ordered, data-dependent decisions to programmable logic.

This page explains the current manuscript's architecture. The [source guide](STATUS.md) maps that architecture to the particular development profile and deployment artifacts packaged in this repository.

![Architecture and consumer-specific exchange](figures/architecture-overview.svg)

## 1. Preserve instance structure on a regular lattice

At 640 × 640 input, P3/P4/P5 contain 6,400, 1,600 and 400 cells. Their 64 latent channels include 48 shared channels and 16 protected channels. Supervised ownership cues define an eight-neighbour lazy walk. Its row-stochastic form keeps the numerical interpretation of diffusion explicit; the levels use 4, 8 and 12 walk steps.

Four signed wavelet bands describe changes between adjacent low-pass responses. The implementation model accumulates each signed band before its final quantization. This avoids subtracting two independently requantized int8 responses and avoids retaining an entire int16 low-pass stack. Walk state, band representation and retained detail have separate numerical roles and word lengths. [Paper, Section 2 and Definition 1.]

AIE workers execute the regular convolution, dense-map, walk, stencil, band and point-wise operations. Channel-shared coefficients let the walk/stencil computations use native matrix instructions. Per-layer partitions account for tile intake, output, local memory, halos and aggregate weight supply. The movement bounds therefore participate directly in choosing a legal execution schedule. [Paper, Section 3 and Lemma 1.]

## 2. Separate shared state from retained detail

Let M assign cells to fragments and R restrict cells to fragment means. For nonempty fragments, RM = I. In real arithmetic,

$$
H=RX,\qquad D=X-MH,\qquad X=MH+D.
$$

H is the shared state; D retains the cell-specific detail. Exchanging an innovation in H does not require sending the full cell tensor through PL.

![Real and integer fragment decomposition, local detail and late residual](figures/representation-flow.svg)

The integer construction matters. For a fragment with integer weighted sum S and positive total weight W, the manuscript specifies

$$
\widehat H_f=\left\lfloor\frac{2S_f+W_f}{2W_f}\right\rfloor,
\qquad \widehat D=X-M\widehat H.
$$

With fixed memberships, weights and scale, and no overflow, adding an integer fragment translation shifts the quotient by the same translation. The retained int16 detail then gives exact reconstruction before requantization. Ordinary reductions retain their specified rounding rules; the quotient's translation property is a distinct contract requirement. [Paper, Equation (1) and Definition 1.]

The final box consumer uses frozen integer detail from the final feature representation. This is distinct from the earlier 48/16 channel split: the sixteen protected channels alone do not define the full box-head input.

## 3. Put ordered decisions in programmable logic

The PL path processes compact fragment information with explicit execution budgets:

| Engine | Computation | Required semantics |
|---|---|---|
| Reserve and linkage | Reserve thin-structure anchors; form fragments using guarded average linkage and certified mutual-nearest-neighbour rounds | Exact comparison order, deterministic ties and counted work. A budget exit refines the completed serial partition. |
| Admissibility | Fuse box hypotheses and apply the calibrated conformal test | One shared mask for both forecast and exact exchange. |
| Posterior | Compute the constrained partner posterior | Block-floating arithmetic, defined rounding and bounded recursion. |
| Screened trust solve | Solve the retained restricted problem with a bounded source set | Screening rule, feasible stored iterate, terminal residual certificate and explicit capped exits. |
| Exchange return | Return selected sources and innovations | Frame/version association and complete payload semantics. |

A certificate for the retained restricted solve applies to that defined problem. Candidate truncation and iteration caps remain explicit branches of the computation; they do not become a certificate for an unrestricted optimum. [Paper, Section 2, Proposition 1 and Lemma 2.]

## 4. Release the forecast and residual to different consumers

The early forecast uses the same admissible fragment set as the exact exchange. It can select the null option, is shrunk and clipped, and incorporates the source-exposure discount. It enters once before the nonlinear bottom-up path.

When the exact exchange completes, the residual is

$$
r=\Delta H-\widehat{\Delta H}.
$$

The class consumer receives the specified projected residual. The box consumer uses its already frozen detail. The exactness claim is relative to this co-designed readout and its prescribed operation order; arbitrary movement of the correction through a nonlinear neck is not an algebraic identity. [Paper, Equations (5)–(6).]

The schedule overlaps linkage with top-down work and the later exchange with ready bottom-up work. In the nominal regime, both joins fit under useful work from the same frame. A matched early-exact control can reach a similar throughput by interleaving a second resident frame; it has a different isolated-frame latency and memory lifetime. This explains why SPLICE-V's benefit should be read using latency, memory and throughput together. [Paper, Figure 4, Equation (9) and Table 3.]

## 5. Communicate the compact boundary

The manuscript accounts for approximately 478 KB/frame from AIE to PL and 57 KB/frame in the reverse direction: 535 KB/frame total. A cell-tensor alternative communicates 3.20 MB/frame. Fragment identities, masks, state and returned innovations cross the boundary; retained detail stays with the array.

![Architectural boundary traffic comparison](figures/paper-communication.svg)

The resulting 5.98× ratio is a derived architecture comparison. ROS 2 camera messages and network transport belong to the application integration described in the [demonstration guide](DEMONSTRATION.md). [Paper, Figure 3 and Section 3.]

## 6. Use one contract across four consumers

| Consumer | Repository entry point | Responsibility |
|---|---|---|
| Integer reference | [reference/splicev_ref/](../reference/splicev_ref/) | Executable arithmetic and decisions; exact-oracle comparisons. |
| AIE | [aie/](../aie/README.md) | Unit bodies, worker classes and persistent graph templates. |
| PL | [pl/](../pl/README.md) | HLS decision engines, kernel tops and word interfaces. |
| PS | [ps/splicev_ps/](../ps/splicev_ps/) | Release identity, buffers, submission, bounded waits and response checks. |

The development ABI uses a 16-word descriptor and an 8-word response header, with a four-word trailer. It identifies the frame, worker, opcode, shape, lengths, token and manifest identity. Rejection statuses are checked before a body executes. Payload sizes and layouts are generated; the [ABI document](../generated/abi/ABI.md) is the exact field reference for that profile.

Host verification connects the manifest to Python reference vectors, C++ PL and AIE bodies, generated worker graphs and PS applications on an emulated device. A hardware release adds its compiled graph, platform, XCLBIN, internal-boundary traces and board measurements. Six conformance boundaries locate disagreements before they become an unexplained difference in final detections.

## 7. Clocks and platform identity

The manuscript uses 34 AIE-ML tiles at 1 GHz and PL at 300 MHz. These are different clock domains. It identifies a Tria VE2302 SOM and Vitis 2025.2 for the reported board runs. The repository's Trenz TE0950 platform templates are board-specific build material; their qualification is described in [platform/README.md](../platform/README.md).

Resource budgets, model-derived service times and measured/operating-point results are collected in [Results](RESULTS.md), with their original source labels intact.
