# Versal inference in a ROS 2 / Gazebo demonstration

[Repository home](../README.md) · [Full MP4](media/ros2-gazebo-versal-demo.mp4) · [Original WebM](media/ros2-gazebo-versal-original.webm) · [Media provenance](media/README.md)

[![Full looping demonstration of the simulated scene and detection overlay](media/ros2-gazebo-versal-demo.gif)](media/ros2-gazebo-versal-demo.mp4)

## What the recording shows

The demonstration connects object detection on the Versal board to a ROS 2 / Gazebo visualization. A simulated vehicle moves through a scene containing pedestrians and other objects. The camera view and returned detection overlay update as the scene changes; green person boxes are visible in the recorded output.

The author identifies this capture as the output of the board-connected detector. The recording retains the actual application labels and timings, which make its specific configuration inspectable.

![Conceptual demonstration dataflow](figures/ros2-gazebo-pipeline.svg)

The diagram explains the integration roles: Gazebo renders the scene, ROS 2 transports camera and detection information, the board performs inference, and the host presents the returned overlay. Arrows describe the conceptual dataflow; exact transport implementation, topic schema and accelerator placement belong to the corresponding runtime release.

## Read the captured configuration

| Field visible in the video | Value / interpretation |
|---|---|
| Camera topic | `/ego/front/image` |
| Overlay topic | `/splicev/overlay` |
| Backend label | `board-graph-wavelet-320x192` |
| Route and status | `SOFTWARE/Dpub | OK` |
| Host timing | Approximately 180–190 ms in the sampled frames |
| Device timing | Approximately 149 ms in the sampled frames |
| Age | `80.0 ms (sim)` |

`SOFTWARE/Dpub` is preserved as displayed. It identifies the route used by this capture; the demonstration caption does not reinterpret it as a measured full AIE/PL execution trace. The paper's nominal benchmark uses 640 × 640 and its declared DDR-to-DDR boundary. The demo is a separate application configuration, so its displayed device/host/age values are not interchangeable with the paper's detector latency, throughput or rail energy.

## Frame association and timing

The application has several timing domains: simulation time, camera publication, transfer, board inference, returned detections and GUI display. A reproducible integration record associates returned boxes with the corresponding image/frame identifier and preserves the source timestamp. Simulation age and wall-clock processing latency answer different questions.

For an experiment using this integration, record the backend and model identity, image size and preprocessing, frame/timestamp association, requested and completed rates, drop policy and timed boundary alongside the board release. The demonstration shows visual integration; quantitative performance belongs to a run with that information recorded.

## Run the demonstration with your board

The application's complete software is in [ros2_gazebo_demo/](../ros2_gazebo_demo/README.md): the Gazebo Harmonic worlds and systems rendered by Ogre2, the ROS 2 Jazzy nodes, the board service and the tool that exports a release, assembles the board's Python runtime, deploys both over SSH and checks the board's detections box for box against the workstation. With a Versal board connected to the workstation, its guide runs this application.

The capture's release, `graph-wavelet-320x192`, is the checkpoint file `weights/splice/Graph-Wavelet.pt` exported with `scripts/versal.py export --weights weights/splice/Graph-Wavelet.pt --imgsz 320 --band 64:416`. That checkpoint is not part of the repository, so the guide's default release is built from the published YOLO26-N weights (`yolo26n-320x192`, overlay `board-yolo26n-320x192`); with the checkpoint in place, the same commands give the capture's release. `SOFTWARE/Dpub` is ONNX Runtime on the board's Cortex-A72 cores.

## Playback

The README embeds the **entire 8.7-second recording** as an infinitely looping animated preview. The MP4 is a higher-resolution H.264 rendition with ordinary video playback controls. The original WebM is also included.

No scene content, detection boxes or status labels were added, removed or retouched. Conversion only resizes/resamples the media for GitHub display. See [media-manifest.json](media/media-manifest.json) for hashes, dimensions and conversion details.

GitHub's animated-image playback follows the viewer's [accessibility/motion settings](https://docs.github.com/en/account-and-profile/how-tos/account-settings/managing-accessibility-settings). A viewer who disables animation can use the video link or poster.
