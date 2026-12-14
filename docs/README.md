# Documentation

[Repository home](../README.md) · [Manuscript](../paper/SPLICE-V.pdf)

## Reading paths

| Goal | Suggested order |
|---|---|
| Understand the research | [Architecture](ARCHITECTURE.md) → [results](RESULTS.md) → [manuscript](../paper/SPLICE-V.pdf) |
| Watch the integrated system | [Demonstration](DEMONSTRATION.md) → [full MP4](media/ros2-gazebo-versal-demo.mp4) → [media provenance](media/README.md) |
| Run the demonstration with a board | [ROS 2 / Gazebo demonstration](../ros2_gazebo_demo/README.md) → [board guide](../ros2_gazebo_demo/versal/README.md) → [runbook](../ros2_gazebo_demo/docs/10_runbook.md) |
| Reproduce CPU checks | [Build and run](BUILD_AND_RUN.md) → [source and validation guide](STATUS.md) → [test suite](../tests/) |
| Train and export a detector | [Detector](../detector/README.md) → [Slurm training guide](../detector/hpc/README.md) → [contracts](../contracts/README.md) |
| Prepare a board build | [Platform](../platform/README.md) → [build and run](BUILD_AND_RUN.md) → [acceptance criteria](../planning/ACCEPTANCE.md) |
| See detections on crowded images | [Detection examples](../README.md#splice-in-crowded-scenes) → [figure files](figures/detections/README.md) |
| Inspect the figures | [Results](RESULTS.md) → [metrics JSON](../paper/metrics.json) → [plot generator](../tools/render_paper_figures.py) |

## Scope and source versions

The current manuscript, the demonstration recording and the executable source profile each have their own identity. The [source and validation guide](STATUS.md) maps those identities to the checks and artifacts they support. In particular, a development manifest is an arithmetic and integration fixture; its status is not a statement that an experiment described in the paper never occurred.

The earlier engineering specification remains available under [archived design notes](archive/IMPLEMENTATION_ROADMAP_2026-11-13.md), with its original date and context. Start with the pages above for the current overview.
