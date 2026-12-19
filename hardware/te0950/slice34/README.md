# SPLICE-V on TE0950 • 34-worker board verification

**The TE0950 booted with the original build and completed the G05 numerical test.** Across five runs of three synthetic suites, the board returned 23,830 response words for 190 commands. The comparison reported zero mismatching commands. Every logical worker received at least one valid Basic command with an output payload.

[Download the compiled archive](artifacts/slice34.tar.xz) · [Platform descriptor](artifacts/te0950_splicev.xpfm) · [Three-page diagram PDF](figures/SPLICE34_diagrams.pdf) · [Board results](evidence/g05.json) · [Checksums](SHA256SUMS)

This record concerns a Trenz TE0950 with a VE2302 and the `dev-synthetic` profile (`deployable=false`). It covers boot verification and worker arithmetic. It does not establish full detector inference, PL engine conformance, throughput, power or accuracy on images.

## What to open

| File | What it contains |
|---|---|
| [sv_graph.h](src/sv_graph.h) and [sv_graph.cpp](src/sv_graph.cpp) | Generated ADF graph, packet splits and merges, worker connections and graph instance `g` |
| [sv_workers.h](src/sv_workers.h) and [eight worker translation units](src/) | Packet input, dispatch and chunked response framing. Each mask from `m01` to `m80` enables one opcode class |
| [sv_units.h](include/sv_units.h), [sv_aie_int.h](include/sv_aie_int.h), [splicev_gen.h](include/splicev_gen.h) | Scalar integer dispatcher, arithmetic helpers and generated contract constants |
| [workers.json](src/workers.json) and [connectivity.cfg](connectivity.cfg) | Logical worker IDs, ports, mover names, PL instances and clock requests |
| [mapping.csv](evidence/mapping.csv) | Compiler core coordinates, program bytes and valid Basic command assignments for each worker |
| [slice34.tar.xz](artifacts/slice34.tar.xz) | Anonymized `libadf.a` and `splicev.xclbin`. See the integrity notes below |
| [te0950_splicev.xpfm](artifacts/te0950_splicev.xpfm) | Original XML platform descriptor. It refers to `hw/te0950_ext.xsa` and `sw/te0950_splicev.spfm`. Those companion exports are external dependencies |
| [build.json](evidence/build.json) | Original file hashes, package UUID, boot-ID change and routed resource and timing summary |

## 1. Follow a command

![Arm host to DDR, four pairs of PL movers, packet routing and 34 AIE workers](figures/01-data-path.svg)

The Arm host starts graph `g` through XRT and the native helper. An MM2S mover streams a command from a memory buffer. The packet header selects a worker on that lane. The worker consumes a 16-word descriptor and input payload, runs its enabled operation and returns an eight-word response header, output words and four trailer words. Response packets carry at most 128 data words each. The merger feeds the corresponding S2MM mover, which writes the response back for comparison.

Four input and four output PLIOs serve **9 + 9 + 8 + 8** workers. The eight movers plus five other PL instances give 13 PL compute units. The graph has eight directional PLIO streams. The compiler assigns packet IDs separately for each lane and direction. See the recorded split and merge maps in [g05.json](evidence/g05.json) before interpreting a worker index as a packet ID.

## 2. Read the placement and coverage

![Physical core map with logical worker IDs, opcode classes and program memory in bytes](figures/02-placement.svg)

The compiler mapped 34 workers onto 34 distinct cores. W0, for example, is the CONV worker at column 8, row 1. The dispatcher provides CONV, GEMM, STENCIL, LUT, PERMUTE, SEGOPS, TAPMOD and HEAD. The largest program occupies 15,792 of 16,384 bytes.

During the five Basic repetitions the host rotated assignments among workers with the same opcode mask. The coverage count excludes commands with no output payload and expected error responses. It measures **logical routing coverage** combined with successful response comparisons. The physical locations come from the compiler mapping, without per-core activity counters.

| Suite | Commands over five repetitions | Response words | Expected non-OK statuses | Mismatches |
|---|---:|---:|---:|---:|
| Basic | 150 | 10,530 | 10 | 0 |
| Toy0 | 20 | 6,770 | 0 | 0 |
| Toy1 | 20 | 6,530 | 0 | 0 |
| **Total** | **190** | **23,830** | **10** | **0** |

The ten negative tests returned the expected error status. The [board record](evidence/g05.json) retains all 15 result rows and the five Basic routing lists. It is an anonymized extract of the G05 JSON and launcher log. The board clock was mis-set, so wall-clock timestamps are omitted. Machine-specific paths, login information and network identifiers are omitted as well. The original board run recorded comparison summaries. Raw captured response streams are unavailable. The [included responses](vectors/units/) are the reference values.

## 3. Check the evidence and replay the dispatcher

![Build flow from ADF, platform and PL kernels to the hardware link and the two verification paths](figures/03-verification.svg)

From the repository root on a little-endian Linux host with Python 3 and a C++17 compiler, run

```bash
cd hardware/te0950/slice34
python3 verify.py
work=$(mktemp -d)
g++ -std=c++17 -O2 -Iinclude host_units.cpp -o "$work/host_units"
SPLICEV_VECTORS="$PWD/vectors" "$work/host_units" basic toy0 toy1
```

The Python audit checks file hashes, frame lengths, per-suite totals, placement and routing coverage. The C++ replay runs the shared dispatcher once per suite and compares every word with the reference. Expect 38 commands and 4,766 words per pass. The board run repeated those suites five times. The host replay bypasses the PL transport and AIE packet network.

### Inspect the archived build

```bash
sha256sum -c SHA256SUMS
tar -xJf artifacts/slice34.tar.xz -C "$work"
(cd "$work" && ar t libadf.a)
(cd "$work" && sha256sum -c "$OLDPWD/artifacts/EXTRACTED.sha256")
# Optional with AMD tools on PATH
xclbinutil --info --input "$work/splicev.xclbin"
```

The original package UUID is `bc885653-0eab-5ba8-5c22-7377d0c58e2f`. The two archived binaries have equal-length substitutions for identifying build paths. In the XCLBIN, only the build and system metadata sections changed. The bitstream and PDI match the originals byte for byte. The embedded boot PDI has the SHA-256 recorded for BOOT.BIN. The ADF archive retains its original member structure. The published copies have **different hashes** and have not been re-linked or run on the board after redaction. Use [EXTRACTED.sha256](artifacts/EXTRACTED.sha256) for those copies. For independently held originals, pass their paths to `python3 verify.py` to compare against [the original build hashes](evidence/build.json).

The XPFM alone cannot reconstruct the platform. For an AIE compilation with a complete matching platform export, set `PLATFORM` to its absolute XPFM path. Run the following from this directory after sourcing Vitis 2025.2.

```bash
src="$PWD"
build=$(mktemp -d)
(
  cd "$build" || exit 1
  v++ -c --mode aie --target=hw --platform="${PLATFORM:?Set PLATFORM first}" \
    --include="$src/src" --include="$src/include" --aie.pl-freq=300 \
    --work_dir=./Work "$src/src/sv_graph.cpp"
)
```

A fresh compilation may assign different packet IDs. Pair any new image with its own compiler mapping and boot files. This is an inspection and replay package. A full board rebuild additionally requires the matching PL objects, platform export, boot environment and host runtime. See the [build guide](../../../docs/BUILD_AND_RUN.md) for the broader workflow.

### Routed implementation

The original 300 MHz PL design was fully routed with 0.001 ns worst setup slack, 0.001 ns worst hold slack and zero failing setup, hold or pulse-width endpoints. It used 112,899 LUTs, 169,258 flip-flops, 94 DSP58s, 95 block RAM tile equivalents and 44 URAMs. The NoC compiler relaxed bandwidth requests (warning 75-4216). Ten rows had positive requests and zero estimated bandwidth. These figures do not demonstrate sustained bandwidth.
