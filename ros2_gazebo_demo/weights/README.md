# Model weights

The demonstration's detector weights are published files and are not stored in this artifact.
Every file is listed in [`manifest.json`](manifest.json) with its SHA-256, size, source and
licence. `weights fetch` downloads a listed file from its source into this folder and keeps it
only if its size and SHA-256 match. A backend that loads weights takes the path from the
demonstration folder, checks the SHA-256 against the manifest, and the run manifest records it
(`weights_sha256`), so every run names the exact file that produced it.

```bash
PYTHONPATH=ros2_ws/src/splicev_hil python3 -m splicev_hil weights fetch --name yolo26n   # the recorded demonstration's model
PYTHONPATH=ros2_ws/src/splicev_hil python3 -m splicev_hil weights fetch                  # every listed file
PYTHONPATH=ros2_ws/src/splicev_hil python3 -m splicev_hil weights check
```

`scripts/setup_host.sh --build` fetches them as well. `weights check` prints `ok` when the
content matches the manifest, `missing` when the file is not there yet (run `weights fetch`), and
`mismatch` when the bytes differ from the manifest. The downloaded files are git-ignored.

## Published YOLO26 (Ultralytics)

| file | model | bytes | SHA-256 |
|---|---|---:|---|
| `yolo26/yolo26n.pt` | YOLO26-N (the board release of the recorded demonstration) | 5 544 453 | `9b09cc8b…a8ad4fef` |
| `yolo26/yolo26s.pt` | YOLO26-S (the **Dpub** baseline) | 20 422 725 | `646f8bc3…db384a1b` |
| `yolo26/yolo26m.pt` | YOLO26-M | 44 255 705 | `401cea9a…0745d0b7` |
| `yolo26/yolo26l.pt` | YOLO26-L | 53 211 173 | `9fe3c544…6b32db26` |
| `yolo26/yolo26x.pt` | YOLO26-X | 118 667 365 | `9fdd44a3…c7003e92` |

All five are the unmodified COCO-trained (80-class) detection checkpoints of
[ultralytics/assets release v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0),
trained with Ultralytics 8.3.222; the manifest holds their full hashes. Licence: **AGPL-3.0**
(<https://ultralytics.com/license>), as stated inside each checkpoint.

`configs/backends/ultralytics_dpub.yaml` (the GPU baseline) loads `weights/yolo26/yolo26s.pt`.
To run another size, point `weights:` at its file. The CPU configuration names `yolo26s.pt`
bare, so Ultralytics downloads it; the backend then checks the download against the manifest
entry of the same name.

## Adding weights

Put the file under `weights/<family>/` (for example `weights/splice/`) and record it in the
manifest; the file itself stays local:

```bash
PYTHONPATH=ros2_ws/src/splicev_hil python3 -m splicev_hil weights add weights/splice/<file>.pt --name <name> \
    --source "<training run / origin>" --license "<licence>" --notes "<dataset, epochs, ...>"
```

A SPLICE backend file (`configs/backends/splice_dfp32.yaml`) names it as
`checkpoint: weights/splice/<file>.pt`, relative to the demonstration folder; the backend checks
it against the manifest and records its SHA-256 in every run.

To see what a file is and how to run it, with a Python environment that has PyTorch and
Ultralytics:

```bash
PYTHONPATH=ros2_ws/src/splicev_hil ~/venvs/splicev/bin/python -m splicev_hil weights inspect weights/<family>/<file>.pt
```

It names the format (a SPLICE detector checkpoint of `splice_det`, an Ultralytics checkpoint, a
state dict, ...), says when the file has the same bytes as a listed one, loads the model through
the backend a run would use, runs it on the shipped Gazebo frames (`versal/samples/gazebo_front`),
writes the backend file to `configs/backends/local/` and prints the `showcase.sh` command. An
Ultralytics checkpoint also goes to the board: `scripts/versal.py export --weights
weights/<family>/<file>.pt`, then `deploy` as for YOLO26.
