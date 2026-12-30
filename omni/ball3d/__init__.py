"""Temporal Geometric 3D Ball Lifter for Sim2Rim-Omni."""

from .features import FEATURE_DIM, SEQ_LEN, STATE_NAMES, build_frame_features

try:
    from .model import Ball3DLifterNet
except ImportError:  # pragma: no cover - CPU-only env without torch
    Ball3DLifterNet = None  # type: ignore[assignment,misc]

__all__ = [
    "FEATURE_DIM",
    "SEQ_LEN",
    "STATE_NAMES",
    "build_frame_features",
    "Ball3DLifterNet",
]
