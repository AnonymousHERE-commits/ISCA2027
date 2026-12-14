"""SPLICE-V hardware-in-the-loop (HIL) core.

This package is the ROS-independent heart of the virtual autonomous-vehicle experiment for
the SPLICE-V graph-wavelet detector (manuscript "SPLICE-V: A Representation-Guided
Architecture for Graph-Wavelet Object Detection on Versal", under review).

It runs in two places:

* the workstation, inside the ROS 2 nodes that connect Gazebo (Ogre2 rendering) to the
  detector and to a fixed vehicle controller, and in the offline evaluation tools;
* the processing system (two Cortex-A72 cores) of the AMD Versal AI Edge VE2302, where
  ``splicev_hil.board.server`` receives camera frames and hands them to the SPLICE-V runtime
  that drives the AIE-ML array and the programmable logic.

Only ``numpy`` is required.  Everything that needs ROS, Gazebo, PyTorch, Ultralytics,
pycocotools or XRT is imported lazily by the module that needs it.

Sub-packages
------------
``protocol``, ``transport``, ``clocksync``   board <-> workstation wire protocol and timing
``admission``, ``pipeline``                 bounded, latest-only perception scheduling
``backends``                                mock / oracle / Ultralytics (Dpub) / SPLICE FP32
                                            (DFP32) / remote board (H) / replay detectors
``board``                                   VE2302-side server, preprocessing, power, affinity
                                            and the SPLICE-V runtime adapters
``geometry``, ``control``, ``tracking``     camera model, hazard assessment, fixed controller,
                                            latency injection
``sim``                                     ROS-free kinematic closed loop (tests, power analysis)
``scenarios``                               scenario grids -> Gazebo SDF worlds + truth
``evaluation``                              detection metrics, events, timing, statistics, reports
``manuscript``, ``budget``                  paper constants and the ingress/energy budget
``implementation``                          where the SPLICE-V implementation is (the artifact root)
"""

__version__ = "0.1.0"

PROTOCOL_NAME = "SVH1"
