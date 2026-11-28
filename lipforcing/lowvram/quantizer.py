"""ZIP64 streaming 14B weight quantizer and INT4/FP8 linear layers for 12 GB GPUs."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import io
import json
import os
from pathlib import Path
import pickle
from typing import TYPE_CHECKING
import zipfile
import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Callable

GROUP_SIZE = 64
FP8_ATTN_BLOCKS = 8  # Early audio-conditioned blocks 0..7 keep 8-bit FP8 attention


def pack_int4_symmetric(weight_f32: torch.Tensor, group_size: int = GROUP_SIZE) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[out, in]` float tensor into packed `uint8` (`2x int4`) + `bfloat16` group scales."""
    out_f, in_f = int(weight_f32.shape[0]), int(weight_f32.shape[1])
    if in_f % group_size != 0 or in_f % 2 != 0:
        raise ValueError(f"in_features={in_f} must be divisible by group_size={group_size} and 2")
    grouped = weight_f32.reshape(out_f, in_f // group_size, group_size)
    max_abs = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scales = (max_abs / 7.0).to(torch.bfloat16)
    q_int = torch.round(grouped / scales.float()).clamp(-8.0, 7.0).to(torch.int8) + 8
    flat_u8 = q_int.to(torch.uint8).reshape(out_f, in_f)
    packed = (flat_u8[:, 0::2] & 0x0F) | ((flat_u8[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), scales.contiguous()


def unpack_int4_to_bf16(qweight: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Unpack `uint8` (`2x int4`) and scale to `[out, in]` in `out_dtype` (Dynamo-friendly)."""
    out_f, in_f, num_groups = qweight.shape[0], qweight.shape[1] * 2, scales.shape[1]
    low, high = (qweight & 0x0F).to(torch.int8) - 8, (qweight >> 4).to(torch.int8) - 8
    unpacked = torch.stack((low, high), dim=-1).reshape(out_f, num_groups, in_f // num_groups)
    return (unpacked.to(dtype=out_dtype) * scales.to(dtype=out_dtype)).reshape(out_f, in_f)


def quantize_fp8_rowwise(weight_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[out, in]` float tensor into `float8_e4m3fn` + `bfloat16` per-row scale."""
    row_max = weight_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
    scale = (row_max / 448.0).to(torch.bfloat16)
    w_fp8 = (weight_f32 / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return w_fp8.contiguous(), scale.contiguous()


class QuantFP8Linear(nn.Module):
    """Inference-only `float8_e4m3fn` linear layer with optional async staging slot."""

    def __init__(self, in_features: int, out_features: int, has_bias: bool, device: torch.device) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        w_init = torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn, device=device)
        self.register_buffer("weight_fp8", w_init)
        self.register_buffer("scale", torch.ones((out_features, 1), dtype=torch.bfloat16, device=device))
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16, device=device))
        else:
            self.bias = None
        self.active_slot: dict[str, torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute `F.linear` using resident GPU buffers or active async-prefetched slot."""
        slot = self.active_slot
        w8 = slot["weight_fp8"] if slot is not None else self.weight_fp8
        sc = slot["scale"] if slot is not None else self.scale
        bi = slot.get("bias") if slot is not None else self.bias
        w_deq = w8.to(dtype=x.dtype) * sc.to(dtype=x.dtype)
        return F.linear(x, w_deq, bi.to(dtype=x.dtype) if bi is not None else None)


class QuantInt4Linear(nn.Module):
    """Inference-only group-64 `INT4` linear layer supporting zero-copy async GPU staging slots."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool,
        device: torch.device,
        dequant_fn: Callable[[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor] = unpack_int4_to_bf16,
    ) -> None:
        super().__init__()
        self.in_features, self.out_features, self.dequant_fn = in_features, out_features, dequant_fn
        qw_init = torch.zeros((out_features, in_features // 2), dtype=torch.uint8, device=device)
        sc_init = torch.ones((out_features, in_features // GROUP_SIZE, 1), dtype=torch.bfloat16, device=device)
        self.register_buffer("qweight", qw_init)
        self.register_buffer("scales", sc_init)
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16, device=device))
        else:
            self.bias = None
        self.active_slot: dict[str, torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unpack 4-bit weights on GPU and compute `F.linear`."""
        slot = self.active_slot
        qw, sc = (slot["qweight"], slot["scales"]) if slot is not None else (self.qweight, self.scales)
        bi = slot.get("bias") if slot is not None else self.bias
        return F.linear(x, self.dequant_fn(qw, sc, x.dtype), bi.to(dtype=x.dtype) if bi is not None else None)


def _drop_file_page_cache(file_path: Path) -> None:
    """Advise Linux kernel to drop clean page-cache pages for `file_path` (`POSIX_FADV_DONTNEED`)."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if callable(fadvise) and isinstance(dontneed, int):
        fd = os.open(str(file_path), os.O_RDONLY)
        try:
            fadvise(fd, 0, 0, dontneed)
        finally:
            os.close(fd)


@dataclass(frozen=True)
class _LazyPthTensor:
    storage_key: str
    dtype: torch.dtype
    offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]


def _read_lazy_tensor(zf: zipfile.ZipFile, prefix: str, spec: _LazyPthTensor) -> torch.Tensor:
    """Read a single tensor storage entry from a `.pth` ZIP64 archive (`<= 140 MiB` peak RAM)."""
    raw = bytearray(zf.read(f"{prefix}data/{spec.storage_key}"))
    flat = torch.frombuffer(raw, dtype=spec.dtype)
    return torch.as_strided(flat, spec.size, spec.stride, spec.offset).clone()


def quantize_14b_to_shards(pth_path: Path, shard_dir: Path, device: torch.device) -> Path:
    """Stream `lipforcing_14b.pth` ZIP64 tensor-by-tensor into 40 `.safetensors` shards (`<0.5 GiB` RAM)."""
    from safetensors.torch import save_file

    manifest_path = shard_dir / "manifest.json"
    if manifest_path.is_file():
        return manifest_path

    shard_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(pth_path, "r") as zf:
        pkl_name = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]

        class _LazyUnpickler(pickle.Unpickler):
            def persistent_load(self, pid: tuple[object, ...]) -> tuple[object, ...]:
                return pid

            def find_class(self, mod: str, name: str) -> object:
                if mod == "torch._utils" and name in ("_rebuild_tensor", "_rebuild_tensor_v2"):
                    return lambda pid, off, sz, st, *_: _LazyPthTensor(
                        str(pid[2]), getattr(pid[1], "dtype"), int(off), tuple(sz), tuple(st),
                    )
                return super().find_class(mod, name)

        raw_ckpt = _LazyUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        if not isinstance(raw_ckpt, dict):
            raise TypeError("Unexpected checkpoint root structure")
        if "model" in raw_ckpt and isinstance(raw_ckpt["model"], dict) and "net" in raw_ckpt["model"]:
            sd = raw_ckpt["model"]["net"]
        elif "net" in raw_ckpt and isinstance(raw_ckpt["net"], dict):
            sd = raw_ckpt["net"]
        else:
            sd = raw_ckpt
        key_map = {(k[len("_core.") :] if k.startswith("_core.") else k): k for k in sd.keys()}

        for blk_idx in range(40):
            blk_pref = f"blocks.{blk_idx}."
            out_tensors: dict[str, torch.Tensor] = {}
            use_fp8_attn = blk_idx < FP8_ATTN_BLOCKS
            for nk in [k for k in key_map if k.startswith(blk_pref)]:
                rel = nk[len(blk_pref) :]
                spec = sd[key_map[nk]]
                src_t = _read_lazy_tensor(zf, prefix, spec) if isinstance(spec, _LazyPthTensor) else spec
                is_quant_w = (
                    rel.endswith(".weight") and src_t.ndim == 2
                    and int(src_t.shape[1]) >= 1024 and int(src_t.shape[1]) % GROUP_SIZE == 0
                    and ("self_attn." in rel or "cross_attn." in rel or "ffn." in rel)
                )
                if is_quant_w:
                    stem = rel[: -len(".weight")]
                    w_gpu = src_t.to(device=device, dtype=torch.float32)
                    if use_fp8_attn and ("self_attn." in rel or "cross_attn." in rel):
                        w8, sc = quantize_fp8_rowwise(w_gpu)
                        out_tensors[f"{stem}.weight_fp8"], out_tensors[f"{stem}.scale"] = w8.cpu(), sc.cpu()
                    else:
                        qw, sc = pack_int4_symmetric(w_gpu)
                        out_tensors[f"{stem}.qweight"], out_tensors[f"{stem}.scales"] = qw.cpu(), sc.cpu()
                    del w_gpu
                else:
                    dt = torch.bfloat16 if src_t.dtype.is_floating_point else src_t.dtype
                    out_tensors[rel] = src_t.to(dtype=dt).contiguous()
                del src_t
            save_file(out_tensors, str(shard_dir / f"block_{blk_idx:02d}.safetensors"))
            del out_tensors
            torch.cuda.empty_cache()
            _drop_file_page_cache(pth_path)

        non_blk: dict[str, torch.Tensor] = {}
        for nk, ok in key_map.items():
            if not nk.startswith("blocks."):
                spec = sd[ok]
                t = _read_lazy_tensor(zf, prefix, spec) if isinstance(spec, _LazyPthTensor) else spec
                non_blk[nk] = t.to(dtype=torch.bfloat16 if t.dtype.is_floating_point else t.dtype).contiguous()
                del t
        save_file(non_blk, str(shard_dir / "non_blocks_bf16.safetensors"))
        del non_blk, sd, raw_ckpt

    gc.collect()
    _drop_file_page_cache(pth_path)
    meta = {"num_blocks": 40, "fp8_attn_blocks": FP8_ATTN_BLOCKS, "group_size": GROUP_SIZE}
    manifest_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return manifest_path
