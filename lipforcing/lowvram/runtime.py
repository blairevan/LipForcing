"""Double-buffered async block-swap runtime and scaled FP8 KV pool for 12 GB GPUs."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import TYPE_CHECKING
import torch
import torch.nn as nn

from .quantizer import QuantFP8Linear, QuantInt4Linear, unpack_int4_to_bf16

if TYPE_CHECKING:
    from collections.abc import Callable


def _install_quant_modules_on_block(
    blk: nn.Module,
    blk_sd: dict[str, torch.Tensor],
    gpu_dev: torch.device,
    pin_cpu: bool,
    dequant_fn: Callable[[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor],
) -> list[tuple[QuantFP8Linear | QuantInt4Linear, dict[str, torch.Tensor]]]:
    """Populate one meta `WanAttentionBlock` onto `gpu_dev` (with quantized weights pinned on CPU if `pin_cpu`)."""
    storage_dev = torch.device("cpu") if pin_cpu else gpu_dev
    cpu_bindings: list[tuple[QuantFP8Linear | QuantInt4Linear, dict[str, torch.Tensor]]] = []

    def _prep(t: torch.Tensor) -> torch.Tensor:
        t_c = t.to(device=storage_dev).contiguous()
        return t_c.pin_memory() if (pin_cpu and gpu_dev.type == "cuda") else t_c

    def _walk(mod: nn.Module, path_prefix: str) -> None:
        for name, child in list(mod.named_children()):
            sub_p = f"{path_prefix}.{name}" if path_prefix else name
            if isinstance(child, nn.Linear):
                if f"{sub_p}.weight_fp8" in blk_sd:
                    ql_fp8 = QuantFP8Linear(child.in_features, child.out_features, child.bias is not None, storage_dev)
                    w8, sc = _prep(blk_sd[f"{sub_p}.weight_fp8"]), _prep(blk_sd[f"{sub_p}.scale"])
                    bi = _prep(blk_sd[f"{sub_p}.bias"]) if f"{sub_p}.bias" in blk_sd else None
                    if pin_cpu:
                        slot_d = {"weight_fp8": w8, "scale": sc, **({"bias": bi} if bi is not None else {})}
                        cpu_bindings.append((ql_fp8, slot_d))
                    else:
                        ql_fp8._buffers["weight_fp8"], ql_fp8._buffers["scale"] = w8, sc
                        if bi is not None:
                            ql_fp8._buffers["bias"] = bi
                    setattr(mod, name, ql_fp8)
                elif f"{sub_p}.qweight" in blk_sd:
                    ql_i4 = QuantInt4Linear(
                        child.in_features, child.out_features, child.bias is not None, storage_dev, dequant_fn,
                    )
                    qw, sc = _prep(blk_sd[f"{sub_p}.qweight"]), _prep(blk_sd[f"{sub_p}.scales"])
                    bi = _prep(blk_sd[f"{sub_p}.bias"]) if f"{sub_p}.bias" in blk_sd else None
                    if pin_cpu:
                        slot_d = {"qweight": qw, "scales": sc, **({"bias": bi} if bi is not None else {})}
                        cpu_bindings.append((ql_i4, slot_d))
                    else:
                        ql_i4._buffers["qweight"], ql_i4._buffers["scales"] = qw, sc
                        if bi is not None:
                            ql_i4._buffers["bias"] = bi
                    setattr(mod, name, ql_i4)
                else:
                    new_lin = nn.Linear(
                        child.in_features, child.out_features,
                        bias=child.bias is not None, device=gpu_dev, dtype=torch.bfloat16,
                    )
                    w_val = blk_sd[f"{sub_p}.weight"].to(device=gpu_dev, dtype=torch.bfloat16)
                    new_lin.weight = nn.Parameter(w_val, requires_grad=False)
                    if child.bias is not None and f"{sub_p}.bias" in blk_sd:
                        b_val = blk_sd[f"{sub_p}.bias"].to(device=gpu_dev, dtype=torch.bfloat16)
                        new_lin.bias = nn.Parameter(b_val, requires_grad=False)
                    setattr(mod, name, new_lin)
            else:
                _walk(child, sub_p)

        for p_name, param in list(mod.named_parameters(recurse=False)):
            fk = f"{path_prefix}.{p_name}" if path_prefix else p_name
            if fk in blk_sd:
                tv = blk_sd[fk].to(device=gpu_dev, dtype=torch.bfloat16)
            else:
                tv = torch.zeros(param.shape, device=gpu_dev, dtype=torch.bfloat16)
            setattr(mod, p_name, nn.Parameter(tv, requires_grad=False))
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if buf.is_meta:
                fk = f"{path_prefix}.{b_name}" if path_prefix else b_name
                if fk in blk_sd:
                    mod._buffers[b_name] = blk_sd[fk].to(device=gpu_dev)
                else:
                    mod._buffers[b_name] = torch.zeros(buf.shape, device=gpu_dev, dtype=buf.dtype)

    _walk(blk, "")
    return cpu_bindings


def load_quantized_14b(
    shard_dir: Path,
    device: torch.device,
    *,
    chunk_size: int = 3,
    local_attn_size: int = 6,
    sink_size: int = 1,
    gpu_blocks: int = 23,
    enable_compile: bool = True,
) -> nn.Module:
    """Load quantized 14B student with double-buffered CUDA stream async prefetch + scaled FP8 KV pool."""
    from safetensors.torch import load_file
    from lipforcing.networks.OmniAvatar.network_causal import CausalOmniAvatarWan, _precompute_freqs_cis_3d

    dequant_fn: Callable[[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor] = unpack_int4_to_bf16
    if enable_compile and device.type == "cuda":
        dequant_fn = torch.compile(unpack_int4_to_bf16)

    with torch.device("meta"):
        model = CausalOmniAvatarWan(
            model_size="14B", in_dim=65, mode="v2v", use_audio=True, audio_hidden_size=32,
            chunk_size=chunk_size, total_num_frames=21, merge_lora=True,
            net_pred_type="flow", schedule_type="rf", mask_all_frames=True, dtype="bf16",
            local_attn_size=local_attn_size, sink_size=sink_size, use_dynamic_rope=True,
        )

    non_blk_sd = load_file(str(shard_dir / "non_blocks_bf16.safetensors"), device="cpu")
    core = model._core
    for sub_name, sub_mod in core.named_children():
        if sub_name != "blocks":
            sub_mod.to(dtype=torch.bfloat16).to_empty(device=device)
            prefix = f"{sub_name}."
            sub_sd = {
                k[len(prefix) :]: v.to(device=device, dtype=torch.bfloat16)
                for k, v in non_blk_sd.items() if k.startswith(prefix)
            }
            sub_mod.load_state_dict(sub_sd, strict=True)
    for p_name, _ in list(core.named_parameters(recurse=False)):
        if p_name in non_blk_sd:
            p_val = non_blk_sd[p_name].to(device=device, dtype=torch.bfloat16)
            setattr(core, p_name, nn.Parameter(p_val, requires_grad=False))
    del non_blk_sd
    core.freqs = tuple(f.to(device) for f in _precompute_freqs_cis_3d(model._head_dim))

    offload_list = list(range(gpu_blocks, 40))
    offload_set = set(offload_list)
    offload_bindings: dict[int, list[tuple[QuantFP8Linear | QuantInt4Linear, dict[str, torch.Tensor]]]] = {}
    for idx, blk in enumerate(core.blocks):
        blk_sd = load_file(str(shard_dir / f"block_{idx:02d}.safetensors"), device="cpu")
        res = _install_quant_modules_on_block(blk, blk_sd, device, pin_cpu=(idx in offload_set), dequant_fn=dequant_fn)
        if idx in offload_set:
            offload_bindings[idx] = res
        del blk_sd
    gc.collect()
    torch.cuda.empty_cache()

    staging_slots: list[list[dict[str, torch.Tensor]]] = [[], []]
    if offload_list:
        for s_i in range(2):
            staging_slots[s_i] = [
                {k: torch.empty_like(v, device=device) for k, v in cd.items()}
                for _, cd in offload_bindings[offload_list[0]]
            ]

    prefetch_stream = torch.cuda.Stream(device=device) if (device.type == "cuda" and offload_list) else None
    slot_ready_events = [torch.cuda.Event() for _ in range(2)] if prefetch_stream is not None else []
    slot_free_events = [torch.cuda.Event() for _ in range(2)] if prefetch_stream is not None else []

    def _prefetch_into_slot(blk_i: int, slot_i: int) -> None:
        if prefetch_stream is not None:
            with torch.cuda.stream(prefetch_stream):
                prefetch_stream.wait_event(slot_free_events[slot_i])
                for (_, cpu_dict), gpu_slot in zip(offload_bindings[blk_i], staging_slots[slot_i]):
                    for k, cpu_t in cpu_dict.items():
                        gpu_slot[k].copy_(cpu_t, non_blocking=True)
                slot_ready_events[slot_i].record(prefetch_stream)

    kv_tok = local_attn_size * 1024
    fp8_k = [torch.zeros((1, kv_tok, 40, 128), dtype=torch.float8_e4m3fn, device=device) for _ in range(40)]
    fp8_v = [torch.zeros((1, kv_tok, 40, 128), dtype=torch.float8_e4m3fn, device=device) for _ in range(40)]
    fp8_k_sc = [torch.ones((1, 1, 40, 1), dtype=torch.bfloat16, device=device) for _ in range(40)]
    fp8_v_sc = [torch.ones((1, 1, 40, 1), dtype=torch.bfloat16, device=device) for _ in range(40)]
    scratch_k = torch.zeros((1, kv_tok, 40, 128), dtype=torch.bfloat16, device=device)
    scratch_v = torch.zeros((1, kv_tok, 40, 128), dtype=torch.bfloat16, device=device)

    def _new_zero_idx() -> torch.Tensor:
        return torch.tensor(0, device=device, dtype=torch.long)

    def _patched_init_caches(
        batch_size: int, total_tokens: int, frame_seqlen: int, dev: torch.device, dt: torch.dtype,
    ) -> None:
        for i in range(40):
            fp8_k[i].zero_()
            fp8_v[i].zero_()
            fp8_k_sc[i].fill_(1.0)
            fp8_v_sc[i].fill_(1.0)
        model._kv_caches = [
            {
                "k": scratch_k, "v": scratch_v,
                "global_end_index": _new_zero_idx(), "local_end_index": _new_zero_idx(),
            }
            for _ in range(40)
        ]
        model._crossattn_caches = [{"is_init": False} for _ in range(40)]

    setattr(model, "_init_caches", _patched_init_caches)
    off_pos_map = {b_i: pos for pos, b_i in enumerate(offload_list)}

    for idx, blk in enumerate(core.blocks):
        def _pre(
            mod: nn.Module, args: tuple[object, ...], kwargs: dict[str, object], b_i: int = idx,
        ) -> tuple[tuple[object, ...], dict[str, object]]:
            if b_i == 0 and offload_list and prefetch_stream is not None:
                slot_free_events[0].record(torch.cuda.current_stream(device))
                slot_free_events[1].record(torch.cuda.current_stream(device))
                _prefetch_into_slot(offload_list[0], 0)
            if b_i in off_pos_map and prefetch_stream is not None:
                pos = off_pos_map[b_i]
                cur_slot = pos % 2
                torch.cuda.current_stream(device).wait_event(slot_ready_events[cur_slot])
                for (q_mod, _), gpu_slot in zip(offload_bindings[b_i], staging_slots[cur_slot]):
                    q_mod.active_slot = gpu_slot
                if pos + 1 < len(offload_list):
                    _prefetch_into_slot(offload_list[pos + 1], (pos + 1) % 2)
            scratch_k.copy_(fp8_k[b_i].to(torch.bfloat16) * fp8_k_sc[b_i])
            scratch_v.copy_(fp8_v[b_i].to(torch.bfloat16) * fp8_v_sc[b_i])
            return args, kwargs

        def _post(
            mod: nn.Module, args: tuple[object, ...], kwargs: dict[str, object], out: object, b_i: int = idx,
        ) -> object:
            if kwargs.get("store_kv"):
                ks = (scratch_k.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-6) / 448.0).to(torch.bfloat16)
                vs = (scratch_v.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-6) / 448.0).to(torch.bfloat16)
                fp8_k_sc[b_i].copy_(ks)
                fp8_v_sc[b_i].copy_(vs)
                fp8_k[b_i].copy_((scratch_k / ks.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
                fp8_v[b_i].copy_((scratch_v / vs.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            if b_i in off_pos_map and prefetch_stream is not None:
                pos = off_pos_map[b_i]
                for q_mod, _ in offload_bindings[b_i]:
                    q_mod.active_slot = None
                slot_free_events[pos % 2].record(torch.cuda.current_stream(device))
            return out

        blk.register_forward_pre_hook(_pre, with_kwargs=True)
        blk.register_forward_hook(_post, with_kwargs=True)

    model.eval()
    return model
