#!/usr/bin/env python3
"""16 GB RAM / 12 GB VRAM sequential LipForcing 14B inference runner (MP4 + optional transparent WebM)."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Protocol, TYPE_CHECKING, cast
import numpy as np

if TYPE_CHECKING:
    import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lipforcing.lowvram.color_restore import compute_ref_lip_target  # noqa: E402
from lipforcing.lowvram.compositor import StreamingDecodeVAEProto, decode_and_mux_outputs  # noqa: E402
from lipforcing.lowvram.grid import LIPFORCING_FPS, build_ping_pong_indices, calculate_lipforcing_grid  # noqa: E402
from lipforcing.lowvram.onnx_audio import (  # noqa: E402
    OnnxFaceDetector, acquire_gpu_admission_lock, encode_wav2vec_stdlib,
    install_optional_stubs, read_host_mem_available_gib, read_pcm16_wav_mono,
)

DEFAULT_T_LIST = (0.999, 0.769, 0.0)


class _StreamingVAEProto(StreamingDecodeVAEProto, Protocol):
    def reset_encode_cache(self) -> None: ...
    def save_encode_cache_state(self) -> object: ...
    def load_encode_cache_state(self, state: object) -> None: ...
    def streaming_encode_chunk(self, chunk: torch.Tensor, device: torch.device) -> torch.Tensor: ...


class _NoiseSchedulerProto(Protocol):
    def forward_process(self, x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor: ...


class _CausalStudentProto(Protocol):
    total_num_frames: int
    noise_scheduler: _NoiseSchedulerProto
    def clear_caches(self) -> None: ...
    def __call__(
        self, noisy: torch.Tensor, t: torch.Tensor, *, condition: dict[str, object],
        cur_start_frame: int, store_kv: bool, is_ar: bool, fwd_pred_type: str, use_gradient_checkpointing: bool,
    ) -> torch.Tensor: ...


def _load_wan_vae(vae_path: Path, device: torch.device) -> _StreamingVAEProto:
    """Load `WanVideoVAE` from `.safetensors` or `.pth` in `bfloat16`."""
    import torch
    from OmniAvatar.models.wan_video_vae import WanVideoVAE

    vae = WanVideoVAE(z_dim=16)
    if vae_path.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(vae_path), device="cpu")
    else:
        sd = torch.load(str(vae_path), map_location="cpu", weights_only=False)
    if not any(k.startswith("model.") for k in sd):
        sd = {"model." + k: v for k, v in sd.items()}
    vae.load_state_dict(sd, strict=True)
    del sd
    gc.collect()
    return cast(_StreamingVAEProto, vae.to(device=device, dtype=torch.bfloat16).eval())


def run_lowvram_pipeline(args: argparse.Namespace) -> dict[str, object]:
    """Execute the 5-stage sequential LipForcing 14B pipeline within 12 GB VRAM and 16 GB Host RAM."""
    os.environ.setdefault("LIPFORCING_FLEX_COMPILE", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    install_optional_stubs()

    lock_fh = acquire_gpu_admission_lock(Path(args.lock_file), args.min_free_vram_gib, args.min_avail_ram_gib)
    work_dir = Path(args.work_dir).expanduser().resolve()
    shutil.rmtree(work_dir, ignore_errors=True)
    try:
        import cv2
        from PIL import Image
        import torch
        from OmniAvatar.utils.latentsync.affine_transform import AlignRestore
        from _common import apply_spatial_mask, frames_to_tensor, load_latentsync_mask
        from lipforcing.lowvram.quantizer import quantize_14b_to_shards
        from lipforcing.lowvram.runtime import load_quantized_14b

        t_wall0 = time.perf_counter()
        device = torch.device("cuda:0")
        if args.vram_fraction > 0.0:
            torch.cuda.set_per_process_memory_fraction(min(0.95, float(args.vram_fraction)), device=0)

        shard_dir = Path(args.shard_dir).expanduser().resolve()
        if not (shard_dir / "manifest.json").is_file():
            if not args.raw_ckpt or not Path(args.raw_ckpt).is_file():
                raise FileNotFoundError(f"Missing quantized shards at {shard_dir} and no valid --raw-ckpt supplied.")
            print(f"[STAGE 0] Quantizing {args.raw_ckpt} -> {shard_dir} via ZIP64 stream...", flush=True)
            t_q0 = time.perf_counter()
            quantize_14b_to_shards(Path(args.raw_ckpt), shard_dir, device)
            print(f"[STAGE 0] Quantization finished in {time.perf_counter() - t_q0:.1f}s.", flush=True)

        frames_dir = work_dir / "rgb_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        wav_16k = work_dir / "audio_16k.wav"
        out_mp4 = Path(args.output).expanduser().resolve()
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        alpha_in = Path(args.alpha_matte).expanduser().resolve() if args.alpha_matte else None
        export_webm = bool(args.export_webm and alpha_in is not None)

        t_s1 = time.perf_counter()
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", str(args.audio),
             "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_16k)],
            check=True,
        )
        pcm, sr = read_pcm16_wav_mono(wav_16k)
        target_frames, gen_latents, gen_frames = calculate_lipforcing_grid(
            len(pcm), sample_rate=sr, fps=LIPFORCING_FPS, chunk_size=args.chunk_size,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-nostdin", "-threads", "8", "-i", str(args.face),
             "-vf", f"fps={LIPFORCING_FPS}", "-compression_level", "1", "-start_number", "0",
             str(frames_dir / "%06d.png")],
            check=True,
        )
        frame_paths = sorted(frames_dir.glob("*.png"))
        orig_h, orig_w = cv2.imread(str(frame_paths[0])).shape[:2]

        alpha_paths: list[Path] | None = None
        if alpha_in is not None:
            alpha_dir = work_dir / "alpha_frames"
            alpha_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-nostdin", "-threads", "8", "-i", str(alpha_in),
                 "-vf", f"fps={LIPFORCING_FPS},format=gray", "-compression_level", "1", "-start_number", "0",
                 str(alpha_dir / "%06d.png")],
                check=True,
            )
            alpha_paths = sorted(alpha_dir.glob("*.png"))

        detector = OnnxFaceDetector(Path(args.onnx_face_dir), det_size=640, use_cuda=True)
        restorer = AlignRestore(resolution=512, device=str(device))
        unique_needed = min(len(frame_paths), gen_frames)
        base_faces: list[torch.Tensor] = []
        base_boxes: list[list[int]] = []
        base_affines: list[np.ndarray] = []
        last_valid: tuple[torch.Tensor, list[int], np.ndarray] | None = None
        for idx in range(unique_needed):
            rgb = cv2.cvtColor(cv2.imread(str(frame_paths[idx])), cv2.COLOR_BGR2RGB)
            bbox, lmk = detector(rgb)
            if bbox is None or lmk is None:
                if last_valid is None:
                    raise RuntimeError(f"No face detected on initial frame {idx}")
                face_t, box, aff_np = last_valid
            else:
                pts3 = np.round([
                    np.mean(lmk[[43, 48, 49, 51, 50]], axis=0),
                    np.mean(lmk[101:106], axis=0),
                    np.mean(lmk[[74, 77, 83, 86]], axis=0),
                ])
                warped, aff_t = restorer.align_warp_face(rgb.copy(), landmarks3=pts3, smooth=True)
                box = [0, 0, int(warped.shape[1]), int(warped.shape[0])]
                resized = cv2.resize(warped, (512, 512), interpolation=cv2.INTER_LANCZOS4)
                face_t = torch.from_numpy(resized).permute(2, 0, 1).contiguous()
                aff_np = aff_t.detach().cpu().float().numpy()
                last_valid = (face_t, box, aff_np)
            base_faces.append(face_t)
            base_boxes.append(box)
            base_affines.append(aff_np)
        del detector, restorer
        gc.collect()
        torch.cuda.empty_cache()
        align_sec = round(time.perf_counter() - t_s1, 2)
        print(f"[STAGE 1] Aligned {unique_needed} frames in {align_sec}s.", flush=True)

        t_s2 = time.perf_counter()
        raw_te = torch.load(str(args.text_emb), map_location="cpu", weights_only=False)
        te_tensor = next(iter(raw_te.values())) if isinstance(raw_te, dict) else raw_te
        text_embeds = te_tensor.reshape(1, 512, 4096).to(device=device, dtype=torch.bfloat16)
        audio_emb = encode_wav2vec_stdlib(
            wav_16k, Path(args.wav2vec_dir), gen_frames, device, fps=LIPFORCING_FPS,
        ).to(dtype=torch.bfloat16)
        print(f"[STAGE 2] Encoded audio & text in {time.perf_counter() - t_s2:.2f}s.", flush=True)

        t_s3 = time.perf_counter()
        cycle_map = build_ping_pong_indices(unique_needed, gen_frames)
        ref_lip_target = compute_ref_lip_target(np.stack([f.permute(1, 2, 0).numpy() for f in base_faces], axis=0))
        mask_img = Image.open(str(args.mask_png)).convert("L").resize((512, 512), Image.Resampling.BILINEAR)
        mask_bin = (np.array(mask_img, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
        latent_mask = load_latentsync_mask(str(args.mask_png), 64, 64).to(device=device, dtype=torch.bfloat16)

        vae = _load_wan_vae(Path(args.vae_ckpt), device)
        num_blocks = gen_latents // args.chunk_size
        vae.reset_encode_cache()
        unmasked_st, masked_st = vae.save_encode_cache_state(), vae.save_encode_cache_state()
        ref_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []

        def _enc_span(s_f: int, e_f: int, apply_m: bool) -> torch.Tensor:
            seq_np = np.stack([base_faces[cycle_map[i]].permute(1, 2, 0).numpy() for i in range(s_f, e_f)], axis=0)
            vt = frames_to_tensor(seq_np)
            if apply_m:
                vt = apply_spatial_mask(vt, mask_bin, mask_all_frames=True)
            lat = vae.streaming_encode_chunk(vt[0].to(device=device, dtype=torch.bfloat16), device=device)
            return lat.squeeze(0).cpu().to(torch.bfloat16)

        with torch.no_grad():
            for blk in range(num_blocks):
                if blk == 0:
                    spans = [(0, 1), (1, 5), (5, 9)]
                else:
                    spans = [(9 + 12 * (blk - 1) + k, 9 + 12 * (blk - 1) + k + 4) for k in (0, 4, 8)]
                vae.load_encode_cache_state(unmasked_st)
                ref_chunks.append(torch.cat([_enc_span(s, e, False) for s, e in spans], dim=1))
                unmasked_st = vae.save_encode_cache_state()
                vae.load_encode_cache_state(masked_st)
                mask_chunks.append(torch.cat([_enc_span(s, e, True) for s, e in spans], dim=1))
                masked_st = vae.save_encode_cache_state()

        ref_seq_lat = torch.cat(ref_chunks, dim=1).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        masked_lat = torch.cat(mask_chunks, dim=1).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        del vae, ref_chunks, mask_chunks, unmasked_st, masked_st
        gc.collect()
        torch.cuda.empty_cache()
        vae_enc_sec = round(time.perf_counter() - t_s3, 2)
        print(f"[STAGE 3] Encoded {gen_latents} reference latents & unloaded VAE in {vae_enc_sec}s.", flush=True)

        t_load0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        student = cast(_CausalStudentProto, load_quantized_14b(
            shard_dir, device, chunk_size=args.chunk_size, local_attn_size=args.local_attn_size,
            sink_size=1, gpu_blocks=args.gpu_blocks, enable_compile=not args.no_compile,
        ))
        student.total_num_frames = gen_latents
        student.clear_caches()
        load_14b_sec = round(time.perf_counter() - t_load0, 2)
        mem_gib = read_host_mem_available_gib()
        print(f"[STAGE 4] Loaded quantized 14B in {load_14b_sec}s (MemAvail={mem_gib:.2f}GiB).", flush=True)

        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        all_noise = torch.randn((1, 16, gen_latents, 64, 64), device=device, dtype=torch.bfloat16)
        t_list_t = torch.tensor(DEFAULT_T_LIST, device=device, dtype=torch.float64)
        t_zero = torch.zeros((1,), device=device, dtype=torch.float64)
        cond: dict[str, object] = {
            "text_embeds": text_embeds, "audio_emb": audio_emb, "mask": latent_mask,
            "ref_latent": ref_seq_lat[:, :, :1].contiguous(), "ref_sequence": None, "masked_video": None,
        }
        pred_chunks: list[torch.Tensor] = []
        min_mem_avail = read_host_mem_available_gib()
        torch.cuda.synchronize(device)
        t_ar0 = time.perf_counter()
        ttff_sec = 0.0
        with torch.no_grad():
            for blk in range(num_blocks):
                cur_start, cur_end = blk * args.chunk_size, (blk + 1) * args.chunk_size
                cond["ref_sequence"], cond["masked_video"] = ref_seq_lat[:, :, :cur_end], masked_lat[:, :, :cur_end]
                noisy = all_noise[:, :, cur_start:cur_end]
                x0_pred = noisy
                for s_i in range(2):
                    x0_pred = student(
                        noisy, t_list_t[s_i].expand(1), condition=cond, cur_start_frame=cur_start,
                        store_kv=False, is_ar=True, fwd_pred_type="x0", use_gradient_checkpointing=False,
                    )
                    if s_i == 0:
                        noisy = student.noise_scheduler.forward_process(
                            x0_pred, torch.randn_like(x0_pred), t_list_t[s_i + 1].expand(1),
                        )
                    else:
                        noisy = x0_pred
                student(
                    x0_pred, t_zero, condition=cond, cur_start_frame=cur_start,
                    store_kv=True, is_ar=True, fwd_pred_type="x0", use_gradient_checkpointing=False,
                )
                pred_chunks.append(x0_pred[0].detach().cpu())
                torch.cuda.synchronize(device)
                if blk == 0:
                    ttff_sec = round(time.perf_counter() - t_ar0, 3)
                if (blk + 1) % 8 == 0 or blk == num_blocks - 1:
                    min_mem_avail = min(min_mem_avail, read_host_mem_available_gib())
                    vram_g = torch.cuda.max_memory_allocated(device) / (1024**3)
                    el = time.perf_counter() - t_ar0
                    print(
                        f"  [AR {blk + 1}/{num_blocks}] {el:.1f}s | VRAM={vram_g:.2f}GiB | RAM={min_mem_avail:.2f}GiB",
                        flush=True,
                    )

        ar_sec = round(time.perf_counter() - t_ar0, 2)
        peak_vram_14b = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
        pred_all = torch.cat(pred_chunks, dim=1)
        student.clear_caches()
        del student, cond, all_noise, ref_seq_lat, masked_lat, text_embeds, audio_emb, pred_chunks
        gc.collect()
        torch.cuda.empty_cache()

        t_s5 = time.perf_counter()
        vae = _load_wan_vae(Path(args.vae_ckpt), device)
        emitted, out_webm = decode_and_mux_outputs(
            vae=vae, pred_all=pred_all, target_frames=target_frames, cycle_map=cycle_map,
            base_faces=base_faces, base_boxes=base_boxes, base_affines=base_affines,
            frame_paths=frame_paths, alpha_paths=alpha_paths, ref_lip_target=ref_lip_target,
            mask_png=Path(args.mask_png), wav_16k=wav_16k, out_mp4=out_mp4, export_webm=export_webm,
            lip_lift_strength=args.lip_lift_strength, orig_h=orig_h, orig_w=orig_w, device=device,
        )
        dec_mux_sec = round(time.perf_counter() - t_s5, 2)
        summary: dict[str, object] = {
            "mp4": str(out_mp4), "webm": str(out_webm) if out_webm is not None else None,
            "frames": emitted, "peak_vram_gib": peak_vram_14b, "min_mem_avail_gib": round(min_mem_avail, 2),
            "align_sec": align_sec, "vae_enc_sec": vae_enc_sec, "load_14b_sec": load_14b_sec,
            "ttff_sec": ttff_sec, "ar_sec": ar_sec, "ar_fps": round(emitted / max(0.01, ar_sec), 2),
            "dec_mux_sec": dec_mux_sec, "wall_sec": round(time.perf_counter() - t_wall0, 2),
        }
        print(f"[DONE] {json.dumps(summary)}", flush=True)
        return summary
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        lock_fh.close()


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser with repository-relative default paths and `LIPFORCING_*` env overrides."""
    ckpt_root = Path(os.environ.get("LIPFORCING_CKPT_DIR", str(REPO_ROOT / "checkpoints")))
    p = argparse.ArgumentParser(description="12 GB VRAM / 16 GB RAM LipForcing 14B inference runner")
    p.add_argument("--face", required=True, help="Input avatar RGB video path")
    p.add_argument("--alpha-matte", default=None, help="Optional grayscale alpha-matte video path")
    p.add_argument("--export-webm", action="store_true", help="Export transparent VP9 yuva420p .webm alongside .mp4")
    p.add_argument("--audio", required=True, help="Driving speech audio path (.wav/.mp3)")
    p.add_argument("--output", required=True, help="Output .mp4 path")
    p.add_argument("--shard-dir", default=os.environ.get("LIPFORCING_SHARD_DIR", str(ckpt_root / "shards_14b_int4")))
    p.add_argument("--raw-ckpt", default=os.environ.get("LIPFORCING_RAW_CKPT", str(ckpt_root / "lipforcing_14b.pth")))
    vae_st = ckpt_root / "Wan2.1_VAE.safetensors"
    vae_def = str(vae_st if vae_st.exists() else ckpt_root / "Wan2.1_VAE.pth")
    p.add_argument("--vae-ckpt", default=os.environ.get("LIPFORCING_VAE_CKPT", vae_def))
    w2v_def = str(ckpt_root / "wav2vec2-base-960h")
    p.add_argument("--wav2vec-dir", default=os.environ.get("LIPFORCING_WAV2VEC_DIR", w2v_def))
    onnx_def = str(ckpt_root / "buffalo_l")
    p.add_argument("--onnx-face-dir", default=os.environ.get("LIPFORCING_ONNX_FACE_DIR", onnx_def))
    ckpt_mask = ckpt_root / "mask.png"
    repo_mask = REPO_ROOT / "OmniAvatar" / "utils" / "latentsync" / "mask.png"
    default_mask = str(ckpt_mask if ckpt_mask.exists() else repo_mask)
    p.add_argument("--mask-png", default=os.environ.get("LIPFORCING_MASK_PNG", default_mask))
    p.add_argument("--text-emb", default=os.environ.get("LIPFORCING_TEXT_EMB", str(ckpt_root / "text_emb_default.pt")))
    p.add_argument("--work-dir", default=os.environ.get("LIPFORCING_WORK_DIR", str(REPO_ROOT / "work_tmp")))
    default_lock = str(Path(tempfile.gettempdir()) / "lipforcing_lowvram_gpu.lock")
    p.add_argument("--lock-file", default=os.environ.get("LIPFORCING_LOCK_FILE", default_lock))
    p.add_argument("--min-free-vram-gib", type=float, default=9.8)
    p.add_argument("--min-avail-ram-gib", type=float, default=6.0)
    p.add_argument("--gpu-blocks", type=int, default=23)
    p.add_argument("--chunk-size", type=int, default=3)
    p.add_argument("--local-attn-size", type=int, default=6)
    p.add_argument("--lip-lift-strength", type=float, default=0.45)
    p.add_argument("--vram-fraction", type=float, default=0.86)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-compile", action="store_true")
    return p


if __name__ == "__main__":
    run_lowvram_pipeline(build_parser().parse_args())
