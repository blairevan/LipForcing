# LipForcing 14B 消费级显卡低显存推理指南（12 GB VRAM / 16 GB System RAM）

本扩展在不改动上游训练与默认推理代码的前提下，新增 [lipforcing/lowvram](../lipforcing/lowvram/__init__.py) 与 [inference_lowvram.py](../scripts/inference/inference_lowvram.py)，使 `LipForcing 14B` 可在 **12 GB 显存（如 NVIDIA RTX 5070）+ 16 GB 主机物理内存** 环境下稳定完成 `1080p` 绿幕 `.mp4` 与透明通道 `.webm`（`VP9 yuva420p`）双格式生产级出片。

---

## 1. 核心架构设计

1. **`ZIP64` 单张量按需流式量化（`quantize_14b_to_shards`）**：
   - 规避 Linux 16 GB 主机内存下 `torch.load(..., mmap=True)` 申请 `28.6 GB` `MAP_PRIVATE` 虚拟内存触发内核超售拒绝（`ENOMEM`）的问题；
   - 通过标准库 `zipfile` + 惰性 `Unpickler` 逐张量流式读取 `.pth`，配合 `POSIX_FADV_DONTNEED` 即时释放页缓存，将 `26.6 GiB` 原始权重压缩为 `8.2 GiB` 分片目录（前 8 层音频敏感层采用 `FP8` Attention + `INT4-g64` FFN，后 32 层采用全 `INT4-g64`，非 Block 层保留 `bfloat16`）。
2. **双缓冲异步锁页预取 + 按头缩放 `FP8` 共享 KV 池（`load_quantized_14b`）**：
   - 默认常驻 `23` 层于 GPU，`17` 层驻留锁页主机内存（Pinned RAM，约 `2.9 GiB`），通过独立 CUDA `prefetch_stream` 双槽位异步预取隐藏 PCIe 传输开销；
   - 40 层共享单组 `bfloat16` 计算缓冲，历史滑窗 KV 按注意力头动态缩放后存储为 `float8_e4m3fn`。
3. **5 阶段串行显存生命周期与多任务自动排队门禁**：
   - 严格按 `ONNX 人脸对齐 -> Wav2Vec2 特征提取 -> WanVAE 参考潜变量编码并卸载 -> 14B 自回归生成并卸载 -> WanVAE 流式解码与 FFmpeg 管道双封装` 顺序执行，消除 `WanVAE`（`~4.5 GiB`）与 `14B` 主干的显存叠加；
   - 内置 `flock` 排他锁与零 CUDA 上下文的 `nvidia-smi` 显存/内存余量等待门禁，支持与同机其他推理进程安全排队。
4. **色彩一致性与双轨透明通道合成（`color_restore.py`）**：
   - 支持显式 `BT.709` 色彩矩阵转换、下颊肤色 `EMA` 增益锁定、嘴唇暗部红度补偿、嘴颊椭圆收敛回贴遮罩（剔除双耳与侧颈绿蚀风险）以及兼容纯色/实拍棚绿的动态下巴透明 `RGBA` 反解。

---

## 2. 权重目录约定

默认读取仓库根目录下 `checkpoints/`（亦可通过环境变量 `LIPFORCING_CKPT_DIR` 或命令行参数覆盖）：

```text
checkpoints/
├── lipforcing_14b.pth          # 首次量化后可归档移除，仅保留 shards_14b_int4/
├── shards_14b_int4/            # 自动生成的 40 层混合量化分片 (~8.2 GiB)
├── Wan2.1_VAE.pth              # 支持 .pth 或 .safetensors
├── wav2vec2-base-960h/         # HuggingFace Wav2Vec2 权重目录
├── buffalo_l/                  # 含 det_10g.onnx 与 2d106det.onnx
├── mask.png                    # LatentSync 口部区域掩码
└── text_emb_default.pt         # 预计算的 "a person talking" [1, 512, 4096] 文本嵌入
```

---

## 3. 命令行调用示例

```bash
# 同时导出 1080p 绿幕 .mp4 与零绿边透明 .webm (VP9 yuva420p)
python -u scripts/inference/inference_lowvram.py \
  --face examples/avatar_rgb.mp4 \
  --alpha-matte examples/avatar_alpha.mp4 \
  --export-webm \
  --audio examples/speech.mp3 \
  --output outputs/result_1080p.mp4

# 仅导出绿幕 .mp4
python -u scripts/inference/inference_lowvram.py \
  --face examples/avatar_rgb.mp4 \
  --audio examples/speech.mp3 \
  --output outputs/result_1080p.mp4
```

### 单元测试与静态检查

```bash
python3 -m unittest discover -s tests -v
ruff check lipforcing/lowvram scripts/inference/inference_lowvram.py tests/test_lowvram_pipeline.py
```

---

## 4. 实测性能与画质基准（RTX 5070 12 GB + 16 GB RAM）

以 `1080×1920`、`26.56s`（`25 fps` 共 `664` 帧，`56` 个自回归块）双轨测试视频为例：

| 指标 | 96 GB 云端 `bf16` 基准 | RTX 5070 (12 GB VRAM / 16 GB RAM) |
| :--- | :--- | :--- |
| 主干权重磁盘占用 | `26.63 GiB` | **`8.20 GiB`**（压缩 `69.2%`） |
| 峰值显存（Peak VRAM） | `37.80 GiB` | **`9.38 GiB`**（下降 `75.2%`，全 56 块恒定） |
| 主机最低可用内存（`MemAvailable`） | > 32 GiB | **`6.15 – 6.86 GiB`**（全程零 Swap 增长、零 OOM） |
| 14B 分片冷加载耗时 | ~18 s | **`10.8 – 11.4 s`** |
| 自回归生成吞吐（AR Rollout） | `6.81 fps` | **`1.86 fps`**（`357.6 s` 完成 56 块） |
| 全链路双格式（`.mp4` + `.webm`）总耗时 | `284.9 s` | **`576.4 – 578.2 s`** |
| 人脸区客观画质（相对 `bf16` 逐帧对比） | 参考基准 | **`PSNR = 46.48 dB`（最低 `42.82 dB`），`SSIM = 0.9946`** |

---

## 修订记录

| 修订时间 | 修订摘要 |
| --- | --- |
| 2026-11-28 15:25:00 +08:00 | 初版创建：新增面向 12 GB 显存 / 16 GB 内存环境的混合量化流式推理架构、命令行用法与客观画质基准说明。 |
| 2026-11-28 16:34:00 +08:00 | 补充 `checkpoints/mask.png` 与 `Wan2.1_VAE.safetensors` 自动探测说明。 |
