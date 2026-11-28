"""Streaming WanVAE latent decoder and dual-pipe FFmpeg compositor (BT.709 MP4 + VP9 Alpha WebM)."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Protocol, TYPE_CHECKING
import numpy as np

from .color_restore import (
    build_mouth_radial_falloff, build_paste_oval_mask,
    build_unmixed_rgba_u8, harmonize_aligned_face,
)
from .grid import LIPFORCING_FPS

if TYPE_CHECKING:
    import torch


class StreamingDecodeVAEProto(Protocol):
    """Protocol for WanVideoVAE streaming decode methods."""

    def reset_decode_cache(self) -> None: ...
    def streaming_decode_chunk(self, chunk: torch.Tensor, device: torch.device) -> torch.Tensor: ...


def decode_and_mux_outputs(
    *,
    vae: StreamingDecodeVAEProto,
    pred_all: torch.Tensor,
    target_frames: int,
    cycle_map: list[int],
    base_faces: list[torch.Tensor],
    base_boxes: list[list[int]],
    base_affines: list[np.ndarray],
    frame_paths: list[Path],
    alpha_paths: list[Path] | None,
    ref_lip_target: np.ndarray,
    mask_png: Path,
    wav_16k: Path,
    out_mp4: Path,
    export_webm: bool,
    lip_lift_strength: float,
    orig_h: int,
    orig_w: int,
    device: torch.device,
) -> tuple[int, Path | None]:
    """Stream-decode predicted latents, inverse-warp composite onto full frames, and mux MP4/WebM."""
    import cv2
    import kornia
    import torch
    from torchvision import transforms
    import torchvision.transforms.functional as tf_v
    from OmniAvatar.utils.latentsync.image_processor import load_fixed_mask

    vae.reset_decode_cache()
    mouth_mask = load_fixed_mask(512, str(mask_png)).float()
    radial_hw = build_mouth_radial_falloff(512, 512)
    paste_oval_np, chin_allow_np = build_paste_oval_mask(512, 512)
    paste_oval_t = torch.from_numpy(paste_oval_np).unsqueeze(0)
    chin_allow_t = torch.from_numpy(chin_allow_np).unsqueeze(0)
    ema_state: dict[str, np.ndarray] = {}
    soft_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    mp4_proc = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{orig_w}x{orig_h}", "-r", str(LIPFORCING_FPS), "-i", "-", "-i", str(wav_16k),
        "-map", "0:v:0", "-map", "1:a:0", "-vf", "scale=in_color_matrix=bt709:out_color_matrix=bt709",
        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out_mp4),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    out_webm = out_mp4.with_suffix(".webm")
    webm_proc = subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{orig_w}x{orig_h}", "-r", str(LIPFORCING_FPS), "-i", "-", "-i", str(wav_16k),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "24",
        "-deadline", "good", "-cpu-used", "4", "-row-mt", "1", "-threads", "8", "-auto-alt-ref", "0",
        "-c:a", "libopus", "-b:a", "128k", str(out_webm),
    ], stdin=subprocess.PIPE, stderr=subprocess.PIPE) if export_webm else None

    emitted = 0
    with torch.no_grad():
        for lat_i in range(int(pred_all.shape[1])):
            lat_chunk = pred_all[:, lat_i : lat_i + 1].to(device=device, dtype=torch.bfloat16)
            dec = vae.streaming_decode_chunk(lat_chunk, device=device)
            frames_f = ((dec[0].permute(1, 0, 2, 3) + 1.0) * 0.5).clamp(0.0, 1.0).float().cpu()
            for k in range(int(frames_f.shape[0])):
                if emitted >= target_frames:
                    break
                src_idx = cycle_map[emitted]
                harm = harmonize_aligned_face(
                    frames_f[k].numpy(), base_faces[src_idx].numpy(), ref_lip_target, radial_hw,
                    ema_state=ema_state, lip_lift_strength=lip_lift_strength,
                )
                face = torch.from_numpy(harm) * (1.0 - mouth_mask) + (base_faces[src_idx].float() / 255.0) * mouth_mask
                x1, y1, x2, y2 = base_boxes[src_idx]
                bh, bw = int(y2 - y1), int(x2 - x1)
                if (bh, bw) not in soft_cache:
                    ra = tf_v.resize(
                        (1.0 - mouth_mask[0:1]) * paste_oval_t, size=[bh, bw],
                        interpolation=transforms.InterpolationMode.BILINEAR, antialias=True,
                    ).unsqueeze(0).to(device=device)
                    rc = tf_v.resize(
                        chin_allow_t, size=[bh, bw],
                        interpolation=transforms.InterpolationMode.BILINEAR, antialias=True,
                    ).unsqueeze(0).to(device=device)
                    pad = max(6, min(bh, bw) // 32)
                    ra[:, :, :pad, :] = ra[:, :, -pad:, :] = ra[:, :, :, :pad] = ra[:, :, :, -pad:] = 0.0
                    soft_cache[(bh, bw)] = (
                        kornia.filters.gaussian_blur2d(ra, (31, 31), (7.5, 7.5)).clamp(0.0, 1.0),
                        rc.clamp(0.0, 1.0),
                    )
                f_255 = tf_v.resize(
                    face, size=[bh, bw], interpolation=transforms.InterpolationMode.BICUBIC, antialias=True,
                ).clamp(0.0, 1.0).unsqueeze(0).to(device=device) * 255.0
                aff_gpu = torch.from_numpy(base_affines[src_idx]).to(device=device, dtype=torch.float32)
                inv_aff = kornia.geometry.transform.invert_affine_transform(aff_gpu)
                sa_b, cc_b = soft_cache[(bh, bw)]
                inv_f = kornia.geometry.transform.warp_affine(
                    f_255, inv_aff, (orig_h, orig_w), mode="bilinear", padding_mode="border",
                )
                inv_a = kornia.geometry.transform.warp_affine(
                    sa_b, inv_aff, (orig_h, orig_w), mode="bilinear", padding_mode="zeros",
                )
                inv_c = kornia.geometry.transform.warp_affine(
                    cc_b, inv_aff, (orig_h, orig_w), mode="bilinear", padding_mode="zeros",
                )
                rgb_o = cv2.cvtColor(cv2.imread(str(frame_paths[src_idx])), cv2.COLOR_BGR2RGB)
                orig_t = torch.from_numpy(rgb_o).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
                go = ((orig_t[:, 1:2] - torch.maximum(orig_t[:, 0:1], orig_t[:, 2:3]) - 20.0) / 55.0).clamp(0.0, 1.0)
                gi = ((inv_f[:, 1:2] - torch.maximum(inv_f[:, 0:1], inv_f[:, 2:3]) - 15.0) / 55.0).clamp(0.0, 1.0)
                go_s, gi_s = go * go * (3.0 - 2.0 * go), gi * gi * (3.0 - 2.0 * gi)
                eff_a = inv_a * (1.0 - go_s * gi_s) * (1.0 - (1.0 - go_s) * gi_s * (1.0 - inv_c))
                comp_t = (eff_a * inv_f + (1.0 - eff_a) * orig_t).round().clamp(0.0, 255.0).to(torch.uint8)
                restored = comp_t.squeeze(0).permute(1, 2, 0).contiguous().cpu().numpy()
                assert mp4_proc.stdin is not None
                mp4_proc.stdin.write(restored.tobytes())
                if webm_proc is not None and webm_proc.stdin is not None and alpha_paths is not None:
                    orig_a = cv2.imread(str(alpha_paths[min(src_idx, len(alpha_paths) - 1)]), cv2.IMREAD_GRAYSCALE)
                    rgba_u8 = build_unmixed_rgba_u8(restored, orig_a, eff_a.squeeze().cpu().numpy())
                    webm_proc.stdin.write(rgba_u8.tobytes())
                emitted += 1

    assert mp4_proc.stdin is not None
    mp4_proc.stdin.close()
    if mp4_proc.wait() != 0:
        err_s = (mp4_proc.stderr.read() if mp4_proc.stderr else b"").decode(errors="replace")
        raise RuntimeError(f"MP4 FFmpeg failed: {err_s}")
    if webm_proc is not None and webm_proc.stdin is not None:
        webm_proc.stdin.close()
        if webm_proc.wait() != 0:
            err_w = (webm_proc.stderr.read() if webm_proc.stderr else b"").decode(errors="replace")
            raise RuntimeError(f"WebM FFmpeg failed: {err_w}")
    return emitted, (out_webm if export_webm else None)
