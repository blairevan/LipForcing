"""Low-VRAM (12 GB GPU / 16 GB Host RAM) inference extensions for LipForcing 14B."""

from __future__ import annotations

from .grid import LIPFORCING_FPS, build_ping_pong_indices, calculate_lipforcing_grid

__all__ = [
    "LIPFORCING_FPS",
    "build_ping_pong_indices",
    "calculate_lipforcing_grid",
]
