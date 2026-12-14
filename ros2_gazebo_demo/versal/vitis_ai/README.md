# YOLO26 on the AIE-ML: Vitis AI 6.1 NPU (stage B)

Vitis AI 6.1 runs networks on the VE2302 through the NPU IP (AIE-ML plus PL). The compiler
turns a model into a **snapshot**: the quantized model and the NPU's execution instructions for
one NPU IP configuration. The board runs the snapshot through VART ML; subgraphs the NPU cannot
run stay on the A72 cores inside the snapshot. The DPU of earlier Vitis AI releases is
deprecated, so this is the route for the VE2302.
([Vitis AI 6.1 documentation](https://vitisai.docs.amd.com/en/6.1/),
[bring your own model](https://vitisai.docs.amd.com/en/6.1/docs/customization_opportunities/byom.html),
[installation](https://vitisai.docs.amd.com/en/latest/docs/quickstart/install.html).)

Two NPU IP configurations exist for the VE2302: `VE2302_NPU_IP_O00_A032_M1` (all AIE-ML
columns) and `VE2302_NPU_IP_O00_A016_M1` (half of them, leaving the rest of the array to
another design, such as SPLICE-V's own graph later).

## What it takes

| item | note |
|---|---|
| the NPU IP licence | from AMD, see "License for NPU IP" in the Vitis AI 6.1 documentation; needed to build the snapshot and the hardware |
| a board image with the NPU | AMD's ready SD-card images are for its VEK280 (VE2802) boards. For the TE0950 or the Tria VE2302 the image is built: a platform with the VE2302 NPU IP (Vivado/Vitis) and PetaLinux with the Vitis AI packages (VART ML, `/etc/vai.sh`, `vart_ml_runner.py`). `scripts/versal.py probe` shows whether an image has them |
| a machine for the snapshot | the Vitis AI 6.1 source (`vitis-ai-6.1.tar`) and its Docker image. Installing Docker changes a machine's networking (bridge interface, iptables rules), so use a machine where that is harmless, not the workstation that runs your server |

Stage A needs none of this: it runs on whatever Linux image the board has now.

## Steps

**1. Workstation: the release and its calibration frames.**

```bash
python3 scripts/versal.py export --model s --raw    # the raw head is the snapshot's input (done in stage A;
                                                    # --force re-exports a release made without --raw)
python3 scripts/versal.py calib releases/yolo26s-640 --frames versal/samples/gazebo_front <more folders> --recursive
```

Calibrate on what the NPU will see: Gazebo camera frames, prepared by the board's own letterbox
(`calib` uses the board's preprocessing code). The 16 shipped frames are a start. Raw camera
frames of your own runs add more: record them with `snapshot_topics:=/ego/front/image` and pass
`runs/<...>/snapshots/ego_front_image` (not the overlay folders: they have boxes drawn in).
`calib` keeps at most 200 frames, spread over everything found (`--max-frames`), in
`releases/yolo26s-640/vitis_ai/calib.npz`; deploy never copies that folder to the board.

**2. Snapshot machine: compile for the NPU IP.**

```bash
tar xf vitis-ai-6.1.tar && cd Vitis-AI && export VITIS_AI_REPO=$PWD
mkdir -p ~/splicev-npu
cp -r <repo>/releases/yolo26s-640 <repo>/versal/vitis_ai/make_snapshot.py ~/splicev-npu/
./docker/run.bash -v ~/splicev-npu:/MY_APP
# inside the container
cd /MY_APP
source $VITIS_AI_REPO/npu_ip/settings.sh VE2302_NPU_IP_O00_A032_M1
python3 make_snapshot.py --release yolo26s-640 --npu-ip $NPU_IP
```

`make_snapshot.py` runs the release's ONNX model with ONNX Runtime on the calibration frames
with `VAISW_SNAPSHOT_DIRECTORY` and `VAISW_QUANTIZATION_NBIMAGES` set, so the Vitis AI stack
quantizes on exactly those frames and writes the snapshot. It then runs the release's parity
frames once more; the documentation says the model answers in FP32 until quantization has run,
so these are the quantized model's answers. Results, next to each other:

```
snapshot.yolo26s-640.raw/                  the snapshot
snapshot.yolo26s-640.raw.splicev.json      how it was made (release, model SHA-256, frames, precision, NPU IP, VAISW settings)
snapshot.yolo26s-640.raw.emulated.npz      the parity frames after quantization
```

Options: `--precision BF16` or `MIXED` (sets `VAISW_FE_PRECISION`; INT8 is the default),
`--images N` (fewer calibration frames). Other `VAISW_*` settings in the environment, such as
`VAISW_QUANTIZATION_MODE` or `VAISW_DEEPQUANTIZATION_USE`, reach the stack unchanged and are
recorded.

**3. Workstation: add the snapshot to the release, deploy, run.**

```bash
python3 scripts/versal.py npu-add releases/yolo26s-640 <copied back>/snapshot.yolo26s-640.raw
python3 scripts/versal.py deploy petalinux@<board-ip> --release releases/yolo26s-640 --engine vart --check --start
python3 scripts/versal.py detect <board-ip>
scripts/showcase.sh configs/backends/local/board-yolo26s-640-vart.yaml crowd_crossing -- mode:=lockstep
```

`npu-add` copies the snapshot into the release (`npu/`), records its SHA-256 over all files
(the runner checks it before loading) and compares the emulated answers with the FP32 ones.
With `--engine vart` the board service runs in the board image's own `python3`, after
`/etc/vai.sh`, because VART lives there; the self-contained runtime of stage A is not used.
To try the snapshot on the board without this repository:
`source /etc/vai.sh && vart_ml_runner.py --snapshot ~/splicev-hil/releases/yolo26s-640/npu/snapshot.yolo26s-640.raw`.

## What the reports say

| report | compares | judged |
|---|---|---|
| `npu-add` | the quantized model in the Vitis AI environment vs the workstation's FP32, on the parity frames | reported: detections matched (same class, IoU ≥ 0.5), unmatched on either side, largest score and box difference. Identical outputs mean the stack never switched to the quantized model during the run, and npu-add says so |
| `check` with `--engine vart` | the NPU on the board vs the workstation's FP32, on the same frames | reported with the same criteria; FP32 on the A72 must agree box for box (stage A), a quantized model is measured |
| engine time in `check` | VART's execute per frame (NPU and the snapshot's CPU subgraphs) | measured on the board |

Results of this path carry `HARDWARE` and `npu-int8` (`npu-bf16`, `npu-mixed` for those
precisions). They are YOLO26 on the NPU IP, not SPLICE-V: the comparison with the manuscript's
Table 3 belongs to stage C.

## Not done here

The repository's tests run every step above with stand-ins for the Vitis AI stack and for
VART (`ros2_ws/src/splicev_bringup/test/test_versal_tool.py`), including the deploy with
`--engine vart` and the detections returned through the board service. The real compiler and
the real NPU have not run in this repository: they need the licence and the board image. Two
things to confirm on the first real run: that the VART ML Python runner accepts the
keyword arguments `snapshot_dir` and `network_name` as used in `board/yolo26.py`, and how the
snapshot reports its input layout and coefficients (`get_input_shape_formats`,
`get_input_types`, `get_input_coeffs`, `get_output_coeffs`); `yolo26-check` on the board shows
both.
