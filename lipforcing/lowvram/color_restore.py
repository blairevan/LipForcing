"""Mouth/skin color harmonization, oval paste-back masking, and green-screen RGBA unmixing."""

from __future__ import annotations

import numpy as np


def _smoothstep(edge0: float, edge1: float, values: np.ndarray) -> np.ndarray:
    """Compute Hermite smoothstep interpolation clamped to `[0.0, 1.0]`."""
    t = np.clip((values - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def build_mouth_radial_falloff(height: int = 512, width: int = 512) -> np.ndarray:
    """Build a smooth `512x512` Gaussian weight centered on the canonical LatentSync mouth."""
    yy, xx = np.mgrid[0:height, 0:width]
    cx, cy = 0.50 * float(width), 0.615 * float(height)
    sx, sy = 0.145 * float(width), 0.095 * float(height)
    return np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)


def build_paste_oval_mask(height: int = 512, width: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Return `(paste_oval_hw, chin_allow_hw)` in `[0.0, 1.0]` excluding ears and side-neck."""
    yy, xx = np.mgrid[0:height, 0:width]
    dx = (xx - 0.50 * float(width)) / (0.31 * float(width))
    dy = (yy - 0.635 * float(height)) / (0.245 * float(height))
    oval = (1.0 - _smoothstep(0.72, 1.12, np.sqrt(dx * dx + dy * dy))).astype(np.float32)
    cdx = (xx - 0.50 * float(width)) / (0.20 * float(width))
    cdy = (yy - 0.84 * float(height)) / (0.10 * float(height))
    chin_allow = (1.0 - _smoothstep(0.65, 1.15, np.sqrt(cdx * cdx + cdy * cdy))).astype(np.float32)
    return oval, chin_allow


def compute_ref_lip_target(faces_hwc_u8: np.ndarray) -> np.ndarray:
    """Estimate the reference speaker's bright coral lip vermilion RGB target in `[0.0, 1.0]`."""
    count = int(faces_hwc_u8.shape[0])
    h, w = int(faces_hwc_u8.shape[1]), int(faces_hwc_u8.shape[2])
    sy0, sy1 = int(0.38 * h), int(0.48 * h)
    lx0, lx1, rx0, rx1 = int(0.22 * w), int(0.34 * w), int(0.66 * w), int(0.78 * w)
    my0, my1, mx0, mx1 = int(0.48 * h), int(0.74 * h), int(0.30 * w), int(0.70 * w)
    step = max(1, count // 48)
    samples: list[np.ndarray] = []
    for idx in range(0, count, step):
        fr = faces_hwc_u8[idx].astype(np.float32) / 255.0
        cheeks = np.concatenate([fr[sy0:sy1, lx0:lx1], fr[sy0:sy1, rx0:rx1]], axis=1)
        ng = (cheeks[..., 1] - np.maximum(cheeks[..., 0], cheeks[..., 2])) <= 0.12
        skin = cheeks[ng].mean(axis=0) if int(ng.sum()) >= 20 else cheeks.mean(axis=(0, 1))
        s_luma = max(0.10, float(0.2126 * skin[0] + 0.7152 * skin[1] + 0.0722 * skin[2]))
        s_nred = float(skin[0] - 0.55 * skin[1] - 0.45 * skin[2]) / s_luma
        roi = fr[my0:my1, mx0:mx1]
        luma = 0.2126 * roi[..., 0] + 0.7152 * roi[..., 1] + 0.0722 * roi[..., 2]
        nrex = (roi[..., 0] - 0.55 * roi[..., 1] - 0.45 * roi[..., 2]) / np.maximum(luma, 0.10) - s_nred
        sel = (nrex > 0.14) & (luma > 0.24)
        if int(sel.sum()) >= 40:
            samples.append(np.percentile(roi[sel], 65, axis=0).astype(np.float32))
    if not samples:
        return np.array([0.67, 0.37, 0.34], dtype=np.float32)
    return np.mean(np.stack(samples, axis=0), axis=0).astype(np.float32)


def harmonize_aligned_face(
    face_chw: np.ndarray,
    orig_chw_u8: np.ndarray,
    ref_lip_target: np.ndarray,
    radial_hw: np.ndarray,
    *,
    ema_state: dict[str, np.ndarray] | None = None,
    lip_lift_strength: float = 0.45,
) -> np.ndarray:
    """Lock cheek illumination via EMA, preserve green-screen background, and lift dark lips."""
    gen_hwc = np.transpose(face_chw, (1, 2, 0)).astype(np.float32, copy=True)
    orig_hwc = np.transpose(orig_chw_u8, (1, 2, 0)).astype(np.float32) / 255.0
    h, w = gen_hwc.shape[:2]
    sy0, sy1 = int(0.38 * h), int(0.50 * h)
    lx0, lx1, rx0, rx1 = int(0.20 * w), int(0.34 * w), int(0.66 * w), int(0.80 * w)

    o_chk = np.concatenate([orig_hwc[sy0:sy1, lx0:lx1], orig_hwc[sy0:sy1, rx0:rx1]], axis=1)
    g_chk = np.concatenate([gen_hwc[sy0:sy1, lx0:lx1], gen_hwc[sy0:sy1, rx0:rx1]], axis=1)
    valid = ((o_chk[..., 1] - np.maximum(o_chk[..., 0], o_chk[..., 2])) <= 0.12) & (
        (g_chk[..., 1] - np.maximum(g_chk[..., 0], g_chk[..., 2])) <= 0.12
    )
    o_skin = o_chk[valid].mean(axis=0) if int(valid.sum()) >= 20 else o_chk.mean(axis=(0, 1))
    g_skin = g_chk[valid].mean(axis=0) if int(valid.sum()) >= 20 else g_chk.mean(axis=(0, 1))
    raw_gain = np.clip(o_skin / np.maximum(g_skin, 0.05), 0.90, 1.12).astype(np.float32)
    if ema_state is not None:
        prev = ema_state.get("s_gain")
        s_gain = (0.75 * prev + 0.25 * raw_gain).astype(np.float32) if prev is not None else raw_gain
        ema_state["s_gain"] = s_gain
    else:
        s_gain = raw_gain

    w_green = _smoothstep(0.08, 0.28, gen_hwc[..., 1] - np.maximum(gen_hwc[..., 0], gen_hwc[..., 2]))[..., None]
    orig_green = (orig_hwc[..., 1] - np.maximum(orig_hwc[..., 0], orig_hwc[..., 2])) > 0.18
    bg_target = orig_hwc[orig_green].mean(axis=0) if int(orig_green.sum()) >= 20 else gen_hwc.mean(axis=(0, 1))
    skin_locked = np.clip(gen_hwc * s_gain[None, None, :], 0.0, 1.0)
    bg_restored = bg_target[None, None, :] if int(orig_green.sum()) >= 20 else gen_hwc
    fixed = skin_locked * (1.0 - w_green) + bg_restored * w_green

    if lip_lift_strength > 0.0:
        fy = 0.2126 * fixed[..., 0] + 0.7152 * fixed[..., 1] + 0.0722 * fixed[..., 2]
        o_s_luma = max(0.10, float(0.2126 * o_skin[0] + 0.7152 * o_skin[1] + 0.0722 * o_skin[2]))
        o_s_nred = float(o_skin[0] - 0.55 * o_skin[1] - 0.45 * o_skin[2]) / o_s_luma
        fnrex = (fixed[..., 0] - 0.55 * fixed[..., 1] - 0.45 * fixed[..., 2]) / np.maximum(fy, 0.10) - o_s_nred
        w_lip = _smoothstep(0.10, 0.24, fnrex) * _smoothstep(0.14, 0.25, fy) * radial_hw * (1.0 - w_green[..., 0])
        shadow_w = 1.0 - _smoothstep(0.22, 0.48, fy)
        alpha = (float(lip_lift_strength) * w_lip * shadow_w)[..., None]
        fixed = np.clip(fixed * (1.0 - alpha) + ref_lip_target[None, None, :] * alpha, 0.0, 1.0)
    return np.transpose(fixed, (2, 0, 1)).astype(np.float32)


def build_unmixed_rgba_u8(
    comp_rgb_u8: np.ndarray,
    orig_alpha_u8: np.ndarray,
    eff_alpha_hw: np.ndarray,
) -> np.ndarray:
    """Update moving chin alpha and unmix green-screen spill into straight `uint8` RGBA."""
    rgb = comp_rgb_u8.astype(np.float32)
    orig_a = orig_alpha_u8.astype(np.float32) / 255.0
    bg_patch = rgb[:32, :32]
    if float(orig_a[:32, :32].mean()) < 0.05:
        c_bg = bg_patch.mean(axis=(0, 1))
    else:
        c_bg = np.array([0.0, 211.0, 0.0], dtype=np.float32)
    g_bg = max(45.0, float(c_bg[1] - (0.68 * c_bg[0] + 0.32 * c_bg[2])) - 6.0)

    a_chroma = np.clip(1.0 - (rgb[..., 1] - (0.68 * rgb[..., 0] + 0.32 * rgb[..., 2])) / g_bg, 0.0, 1.0)
    w_paste = np.clip(eff_alpha_hw.astype(np.float32), 0.0, 1.0)
    final_a = np.clip(w_paste * a_chroma + (1.0 - w_paste) * orig_a, 0.0, 1.0)

    a_3d = final_a[..., None]
    unmixed = np.where(a_3d > 0.01, (rgb - (1.0 - a_3d) * c_bg[None, None, :]) / np.maximum(a_3d, 0.06), 0.0)
    unmixed = np.clip(unmixed, 0.0, 255.0)
    edge_w = np.clip((0.96 - a_3d) / 0.35, 0.0, 1.0) * np.clip(a_3d / 0.05, 0.0, 1.0)
    max_rb = np.maximum(unmixed[..., 0:1], unmixed[..., 2:3])
    min_rb = np.minimum(unmixed[..., 0:1], unmixed[..., 2:3])
    g_cap = max_rb * 0.92 + min_rb * 0.08
    clean_g = unmixed[..., 1:2] * (1.0 - edge_w) + np.minimum(unmixed[..., 1:2], g_cap) * edge_w
    rgba = np.concatenate([unmixed[..., 0:1], clean_g, unmixed[..., 2:3], final_a[..., None] * 255.0], axis=-1)
    return rgba.round().clip(0.0, 255.0).astype(np.uint8)
