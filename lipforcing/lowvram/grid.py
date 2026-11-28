"""Temporal frame-grid rounding and seamless ping-pong index mapping for LipForcing 14B."""

from __future__ import annotations

import math

LIPFORCING_FPS = 25


def calculate_lipforcing_grid(
    audio_samples: int,
    sample_rate: int = 16000,
    fps: int = LIPFORCING_FPS,
    chunk_size: int = 3,
) -> tuple[int, int, int]:
    """Compute `(target_video_frames, gen_latent_frames, gen_video_frames)` without tail truncation.

    Rounds UP latent frames to a multiple of `chunk_size` under Wan 2.1 VAE's `1 + 4*(L - 1)` grid so
    trailing speech syllables are never clipped, then trims emitted video to `target_video_frames`.
    """
    if audio_samples <= 0 or sample_rate <= 0 or fps <= 0 or chunk_size <= 0:
        raise ValueError("audio_samples, sample_rate, fps, and chunk_size must all be positive.")
    duration_sec = audio_samples / float(sample_rate)
    target_video_frames = max(1, int(round(duration_sec * fps)))
    min_latents = 1 if target_video_frames <= 1 else 1 + math.ceil((target_video_frames - 1) / 4.0)
    gen_latent_frames = max(chunk_size, math.ceil(min_latents / float(chunk_size)) * chunk_size)
    gen_video_frames = 1 + (gen_latent_frames - 1) * 4
    return target_video_frames, gen_latent_frames, gen_video_frames


def build_ping_pong_indices(source_frame_count: int, required_frames: int) -> list[int]:
    """Map `required_frames` onto `[0 .. source_frame_count - 1]` with endpoint-deduplicated ping-pong."""
    if source_frame_count <= 0 or required_frames <= 0:
        raise ValueError("source_frame_count and required_frames must be positive.")
    if source_frame_count == 1:
        return [0] * required_frames
    if source_frame_count >= required_frames:
        return list(range(required_frames))
    cycle = list(range(source_frame_count)) + list(range(source_frame_count - 2, 0, -1))
    period = len(cycle)
    return [cycle[idx % period] for idx in range(required_frames)]
