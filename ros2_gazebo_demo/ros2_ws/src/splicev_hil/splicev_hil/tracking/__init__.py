"""Temporal association of detections (ground-plane constant-velocity tracks).

SPLICE fragment ids are *within-image* identities and are not reused across frames; the
experiment's temporal correspondence is this separate, detector-agnostic tracker, applied
identically to every comparator.
"""
from .tracker import GroundTracker, Track

__all__ = ["GroundTracker", "Track"]
