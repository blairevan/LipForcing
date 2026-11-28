"""Pure-ONNX face alignment, stdlib WAV Wav2Vec2 encoding, and VRAM/RAM queue admission."""

from __future__ import annotations

import fcntl
import importlib.machinery
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types
from typing import IO, TYPE_CHECKING
import wave
import numpy as np

if TYPE_CHECKING:
    import torch

LMK_ADAPT_ORIGIN_ORDER: tuple[int, ...] = (
    1, 10, 12, 14, 16, 3, 5, 7, 0, 23, 21, 19, 32, 30, 28, 26,
    17, 43, 48, 49, 51, 50, 102, 103, 104, 105, 101, 73, 74, 86,
)


def install_optional_stubs() -> None:
    """Install lightweight module stubs for unused optional dependencies during inference."""
    optional_mods = (
        "soxr", "boto3", "hydra", "python_speech_features",
        "librosa", "soundfile", "insightface", "insightface.app",
    )
    for mod_name in optional_mods:
        if mod_name not in sys.modules:
            try:
                __import__(mod_name)
            except ModuleNotFoundError:
                m = types.ModuleType(mod_name)
                m.__spec__ = importlib.machinery.ModuleSpec(mod_name, loader=None)
                if mod_name == "insightface.app":
                    setattr(m, "FaceAnalysis", object)
                sys.modules[mod_name] = m
    if "insightface" in sys.modules and "insightface.app" in sys.modules:
        setattr(sys.modules["insightface"], "app", sys.modules["insightface.app"])
    try:
        import loguru  # noqa: F401
    except ModuleNotFoundError:
        class _LoggerStub:
            def remove(self, *a: object, **kw: object) -> None: ...
            def add(self, *a: object, **kw: object) -> int: return 0
            def opt(self, *a: object, **kw: object) -> _LoggerStub: return self
            def trace(self, *a: object, **kw: object) -> None: ...
            def debug(self, *a: object, **kw: object) -> None: ...
            def info(self, msg: object, *a: object, **kw: object) -> None: print(msg, flush=True)
            def warning(self, msg: object, *a: object, **kw: object) -> None: print(msg, flush=True)
            def error(self, msg: object, *a: object, **kw: object) -> None: print(msg, flush=True)
            def critical(self, msg: object, *a: object, **kw: object) -> None: print(msg, flush=True)

        lg = types.ModuleType("loguru")
        lg.__spec__ = importlib.machinery.ModuleSpec("loguru", loader=None)
        setattr(lg, "logger", _LoggerStub())
        sys.modules["loguru"] = lg


def read_host_mem_available_gib() -> float:
    """Return available Linux host memory in GiB (or `16.0` on non-Linux hosts)."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 16.0
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024.0 * 1024.0)
    return 16.0


def query_nvidia_free_vram_gib() -> float:
    """Query free GPU0 VRAM in GiB via `nvidia-smi` without creating a CUDA context."""
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return 12.0
    return float(proc.stdout.strip().splitlines()[0]) / 1024.0


def acquire_gpu_admission_lock(
    lock_path: Path,
    min_free_vram_gib: float = 9.8,
    min_avail_ram_gib: float = 6.0,
    poll_sec: float = 5.0,
) -> IO[str]:
    """Acquire exclusive file lock and wait until GPU VRAM and Host RAM satisfy headroom budgets."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("w", encoding="utf-8")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    while True:
        free_vram, avail_ram = query_nvidia_free_vram_gib(), read_host_mem_available_gib()
        if free_vram >= min_free_vram_gib and avail_ram >= min_avail_ram_gib:
            fh.write(f"pid={os.getpid()} free_vram_gib={free_vram:.2f} avail_ram_gib={avail_ram:.2f}\n")
            fh.flush()
            return fh
        msg = (
            f"[QUEUE] Waiting for GPU/RAM headroom "
            f"(VRAM={free_vram:.2f}/{min_free_vram_gib:.1f}GiB, RAM={avail_ram:.2f}/{min_avail_ram_gib:.1f}GiB)..."
        )
        print(msg, flush=True)
        time.sleep(poll_sec)


class OnnxFaceDetector:
    """Zero-Cython ONNX Runtime wrapper for InsightFace `det_10g.onnx` + `2d106det.onnx`."""

    def __init__(self, model_dir: Path, det_size: int = 640, use_cuda: bool = True) -> None:
        import onnxruntime as ort

        det_onnx = model_dir / "det_10g.onnx"
        lmk_onnx = model_dir / "2d106det.onnx"
        if not det_onnx.is_file() or not lmk_onnx.is_file():
            raise FileNotFoundError(f"Expected det_10g.onnx and 2d106det.onnx inside {model_dir}")

        self.det_size = det_size
        avail = ort.get_available_providers()
        prefer_cuda = use_cuda and "CUDAExecutionProvider" in avail
        try:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if prefer_cuda else ["CPUExecutionProvider"]
            self.det_sess = ort.InferenceSession(str(det_onnx), providers=providers)
            self.lmk_sess = ort.InferenceSession(str(lmk_onnx), providers=providers)
        except Exception:
            self.det_sess = ort.InferenceSession(str(det_onnx), providers=["CPUExecutionProvider"])
            self.lmk_sess = ort.InferenceSession(str(lmk_onnx), providers=["CPUExecutionProvider"])
        self.det_in_name = self.det_sess.get_inputs()[0].name
        self.lmk_in_name = self.lmk_sess.get_inputs()[0].name

    def __call__(
        self, frame_rgb: np.ndarray, threshold: float = 0.5,
    ) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
        """Detect largest valid face bbox and 106 2D landmarks on an `[H, W, 3]` `uint8` RGB image."""
        import cv2

        f_h, f_w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
        im_ratio = float(f_h) / float(f_w)
        if im_ratio > 1.0:
            new_h = self.det_size
            new_w = max(1, int(new_h / im_ratio))
        else:
            new_w = self.det_size
            new_h = max(1, int(new_w * im_ratio))
        det_scale = float(new_h) / float(f_h)

        resized = cv2.resize(frame_rgb, (new_w, new_h))
        det_img = np.zeros((self.det_size, self.det_size, 3), dtype=np.uint8)
        det_img[:new_h, :new_w] = resized
        det_blob = ((det_img[:, :, ::-1].astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outs = self.det_sess.run(None, {self.det_in_name: det_blob})

        candidates: list[tuple[float, list[float]]] = []
        for idx, stride in enumerate((8, 16, 32)):
            scores = np.asarray(outs[idx], dtype=np.float32).reshape(-1)
            deltas = np.asarray(outs[idx + 3], dtype=np.float32) * float(stride)
            keep = np.where(scores >= threshold)[0]
            if keep.size == 0:
                continue
            hf, wf = self.det_size // stride, self.det_size // stride
            grid_xy = np.stack(np.mgrid[:hf, :wf][::-1], axis=-1).reshape(-1, 2)
            ac = np.repeat(grid_xy, 2, axis=0).astype(np.float32) * float(stride)
            for k in keep.tolist():
                cx, cy = float(ac[k, 0]), float(ac[k, 1])
                d = deltas[k]
                bx1, by1 = (cx - float(d[0])) / det_scale, (cy - float(d[1])) / det_scale
                bx2, by2 = (cx + float(d[2])) / det_scale, (cy + float(d[3])) / det_scale
                bw, bh = bx2 - bx1, by2 - by1
                if bw < 50.0 or bh < 80.0 or (bw / bh) > 1.5 or (bw / bh) < 0.2:
                    continue
                candidates.append((bw * bh, [bx1, by1, bx2, by2]))

        if not candidates:
            return None, None
        _, best_box = max(candidates, key=lambda item: item[0])
        bx1, by1, bx2, by2 = best_box
        bw, bh = bx2 - bx1, by2 - by1
        cx, cy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5
        sc = 192.0 / (max(bw, bh) * 1.5)
        mat = np.array([[sc, 0.0, 96.0 - cx * sc], [0.0, sc, 96.0 - cy * sc]], dtype=np.float32)
        crop = cv2.warpAffine(frame_rgb, mat, (192, 192), borderValue=0.0)
        lmk_in = crop[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)
        pred = np.asarray(self.lmk_sess.run(None, {self.lmk_in_name: lmk_in})[0], dtype=np.float32).reshape(106, 2)
        lmk = np.round(((pred + 1.0) * 96.0 - mat[:, 2]) / sc).astype(np.int64)

        half_coord = np.mean([lmk[74], lmk[73]], axis=0)
        sub_lmk = lmk[list(LMK_ADAPT_ORIGIN_ORDER)]
        half_dist = float(np.max(sub_lmk[:, 1])) - float(half_coord[1])
        upper_bound = int(float(half_coord[1]) - half_dist)
        x1 = int(np.min(sub_lmk[:, 0]))
        y1 = upper_bound
        x2 = int(np.max(sub_lmk[:, 0]))
        y2 = int(np.max(sub_lmk[:, 1]))
        if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
            x1, y1, x2, y2 = int(bx1), int(by1), int(bx2), int(by2)
        span_x = x2 - x1
        y2 = min(f_h, y2 + int(span_x * 0.1))
        x1 = max(0, x1 - int(span_x * 0.05))
        y1 = max(0, y1)
        x2 = min(f_w, x2 + int(span_x * 0.05))
        return (x1, y1, x2, y2), lmk


def read_pcm16_wav_mono(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read a mono or multi-channel `pcm_s16le` `.wav` file into mono `float32` `[-1, 1]`."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth}")
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm, sr


def encode_wav2vec_stdlib(
    wav_16k_path: Path,
    wav2vec_dir: Path,
    num_video_frames: int,
    device: torch.device,
    fps: int = 25,
) -> torch.Tensor:
    """Encode 16kHz WAV to `[1, num_video_frames, 10752]` Wav2Vec2 features without `librosa`."""
    import torch
    import torch.nn.functional as F
    from transformers import Wav2Vec2FeatureExtractor
    from OmniAvatar.models.wav2vec import Wav2VecModel

    audio_np, sr = read_pcm16_wav_mono(wav_16k_path)
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz WAV, got {sr} Hz")

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(wav2vec_dir))
    w2v = Wav2VecModel.from_pretrained(str(wav2vec_dir), attn_implementation="eager")
    w2v.feature_extractor.requires_grad_(False)
    w2v = w2v.to(device).float().eval()

    in_vals = np.squeeze(extractor(audio_np, sampling_rate=16000).input_values)
    in_t = torch.from_numpy(in_vals).float().to(device=device).unsqueeze(0)
    samples_per_frame = 16000 // fps
    total_audio_frames = max(math.ceil(in_t.shape[1] / samples_per_frame), num_video_frames)
    pad_len = total_audio_frames * samples_per_frame - int(in_t.shape[1])
    if pad_len > 0:
        in_t = F.pad(in_t, (0, pad_len))

    with torch.no_grad():
        hs = w2v(in_t, seq_len=total_audio_frames, output_hidden_states=True)
        emb = hs.last_hidden_state
        for layer_h in hs.hidden_states:
            emb = torch.cat((emb, layer_h), dim=-1)
    out = emb[:, :num_video_frames, :].detach().clone()
    del w2v, extractor, in_t, hs, emb
    torch.cuda.empty_cache()
    return out
