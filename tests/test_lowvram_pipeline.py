"""Unit tests for the 12 GB VRAM / 16 GB RAM LipForcing 14B low-VRAM inference package."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import wave
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
INFER_DIR = REPO_ROOT / "scripts" / "inference"
for _p in (str(REPO_ROOT), str(INFER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from inference_lowvram import build_parser  # noqa: E402
from lipforcing.lowvram.color_restore import build_unmixed_rgba_u8  # noqa: E402
from lipforcing.lowvram.grid import build_ping_pong_indices, calculate_lipforcing_grid  # noqa: E402
from lipforcing.lowvram.onnx_audio import LMK_ADAPT_ORIGIN_ORDER, read_pcm16_wav_mono  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class LowVramPipelineTests(unittest.TestCase):
    """Syntax, modularity, type-hygiene, grid, audio, RGBA unmix, and quantizer tests."""

    def test_all_lowvram_modules_parse_respect_400_lines_and_ban_type_bypass(self) -> None:
        """All low-VRAM modules parse cleanly, stay `<= 400` lines, and contain zero type bypasses."""
        rel_paths = (
            "lipforcing/lowvram/__init__.py",
            "lipforcing/lowvram/grid.py",
            "lipforcing/lowvram/color_restore.py",
            "lipforcing/lowvram/compositor.py",
            "lipforcing/lowvram/onnx_audio.py",
            "lipforcing/lowvram/quantizer.py",
            "lipforcing/lowvram/runtime.py",
            "scripts/inference/inference_lowvram.py",
        )
        for rel in rel_paths:
            source = (REPO_ROOT / rel).read_text(encoding="utf-8")
            ast.parse(source, filename=rel)
            self.assertLessEqual(len(source.splitlines()), 400, f"{rel} exceeds 400 lines")
            self.assertNotIn("type: ignore", source, f"{rel} contains forbidden type: ignore")
            self.assertNotIn("Any", source, f"{rel} contains forbidden Any")

    def test_grid_and_ping_pong_prevent_truncation_and_duplicate_endpoints(self) -> None:
        """Temporal grid rounds UP to `chunk_size` multiples; ping-pong deduplicates turnaround frames."""
        target_f, gen_lat, gen_f = calculate_lipforcing_grid(int(round(26.56254 * 16000)), 16000, 25, 3)
        self.assertEqual((target_f, gen_lat, gen_f), (664, 168, 669))
        self.assertEqual(build_ping_pong_indices(4, 9), [0, 1, 2, 3, 2, 1, 0, 1, 2])

    def test_read_pcm16_wav_mono_and_studio_green_unmix(self) -> None:
        """Stdlib WAV reader normalizes samples and RGBA unmixer zeroes studio green `[47, 170, 74]`."""
        with tempfile.TemporaryDirectory() as tmp:
            wav_p = Path(tmp) / "tone.wav"
            samples_i16 = np.array([0, 16384, -16384, 32767], dtype=np.int16)
            with wave.open(str(wav_p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(samples_i16.tobytes())
            pcm, sr = read_pcm16_wav_mono(wav_p)
            self.assertEqual((sr, pcm.shape, len(LMK_ADAPT_ORIGIN_ORDER)), (16000, (4,), 30))
            self.assertAlmostEqual(float(pcm[1]), 0.5, places=4)

        rgb = np.broadcast_to(np.array([47, 170, 74], dtype=np.uint8), (64, 64, 3)).copy()
        rgb[40:56, 24:40] = np.array([210, 170, 155], dtype=np.uint8)
        orig_a = np.zeros((64, 64), dtype=np.uint8)
        eff_a = np.ones((64, 64), dtype=np.float32)
        rgba = build_unmixed_rgba_u8(rgb, orig_a, eff_a)
        self.assertEqual(int(rgba[8, 8, 3]), 0)
        self.assertEqual(int(rgba[48, 32, 3]), 255)

    def test_cli_defaults_use_repo_relative_paths(self) -> None:
        """CLI parser configures 12 GB VRAM defaults and repository-relative checkpoint locations."""
        parsed = build_parser().parse_args(["--face", "in.mp4", "--audio", "in.wav", "--output", "out.mp4"])
        self.assertEqual(parsed.gpu_blocks, 23)
        self.assertEqual(parsed.local_attn_size, 6)
        self.assertTrue(str(parsed.shard_dir).startswith(str(REPO_ROOT)))

    @unittest.skipUnless(HAS_TORCH, "torch only available on GPU runtime")
    def test_int4_and_fp8_quantization_roundtrip_snr(self) -> None:
        """Group-64 INT4 and row-wise FP8 quantizers reconstruct random matrices with low relative error."""
        import torch
        from lipforcing.lowvram.quantizer import pack_int4_symmetric, quantize_fp8_rowwise, unpack_int4_to_bf16

        torch.manual_seed(0)
        w = torch.randn((128, 256), dtype=torch.float32) * 0.05
        qw, sc = pack_int4_symmetric(w, group_size=64)
        w_rec = unpack_int4_to_bf16(qw, sc, torch.bfloat16).float()
        self.assertLess(float((w - w_rec).norm() / w.norm()), 0.14)
        w8, sc8 = quantize_fp8_rowwise(w)
        self.assertLess(float((w - (w8.to(torch.bfloat16) * sc8).float()).norm() / w.norm()), 0.05)


if __name__ == "__main__":
    unittest.main()
