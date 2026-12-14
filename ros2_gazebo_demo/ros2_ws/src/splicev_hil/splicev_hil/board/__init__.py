"""Board side of the HIL: the inference service that runs on the VE2302 processing system.

``server``          threaded SVH1 server: receive -> admission -> runner -> result
``frame_api``       the runner interface and the full-frame contract the SPLICE-V runtime must meet
``runners``         the mock runner used for plumbing and transport studies
``splicev_adapter`` adapters onto the SPLICE-V implementation (PS runtime in Python/XRT)
``preprocess``      camera frame -> model input (exact size or letterbox, channel order, int8)
``power``           hwmon rail sampling and energy per completed frame
``affinity``        CPU pinning of the I/O and device threads on the two Cortex-A72 cores

The manuscript keeps Python outside the deterministic frame path (Fig. 3(b)): one high-level
submission triggers the whole frame schedule on the device, and the PS only loads,
configures, launches and collects.  This service respects that split: it measures its own
receive, queue and preprocessing time separately from the device interval.
"""
