# Refiner 合成数据全量生产 TODO

总目标：**34,578 条净有效数据**（512x512, 24fps, 107 帧, 100% 真实音频, 必须同时通过质量门控并完成 `mesh_v6.npz` + `mesh_v6.mp4` 提取）。

## 配额总表（锁定，不可改动）

| 阶段 | 类别 | 净有效目标 | 生成引擎 | 数据源 | 关键门控 / 分布 | 状态 |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **Phase 1（本批已上传）** | `01_表情退化` | 5,300 | PerformRecast (`mode=1`) | VidDub 严格档 | 防糊门控 `sharp_ratio >= 0.48 & deg_sharp >= 35.0`；6 类非微笑高唤醒表情 | **可立即批量跑** |
| **Phase 1（本批已上传）** | `02_说话改说不同的话` | 7,358 | VidDub 2-step (`contour`) | VidDub 严格档 | 16kHz 异人真实语音驱动 | **可立即批量跑** |
| **Phase 1（本批已上传）** | `04_说话改沉默` | 5,270 | VidDub 2-step (`box` + 补丁) | VidDub 严格档 + VividHead（已预检） | **硬门控 `inner/outer max <= 0.10 & med <= 0.07`**（严禁放宽）；不得使用 VidDub 标准档 | **可立即批量跑** |
| **Phase 1（本批已上传）** | `07_口型时间错位` | 3,150 | PerformRecast (3D 17pt 嘴部偏移) | VidDub 严格档 | 偏移分布锁定：`±2~5f (20%) / ±6~12f (40%) / ±13~15f (40%)`；防糊门控同 01 | **可立即批量跑** |
| **Phase 2（待补传）** | `03_沉默改说话` | 4,500 | VidDub 2-step (`contour`) | Seamless Interaction (`VAD=0`) | 等本地 Seamless Interaction 600~800 分片下载完后切片并补传 HF | 等待下载 |
| **Phase 2（待补传）** | `05_微笑改说话` | 4,500 | VidDub 2-step (`contour`) | Seamless Interaction (`VAD=0`, `val_p75>=0.42`) | 同上 | 等待下载 |
| **Phase 2（待补传）** | `06_微笑改沉默` | 4,500 | PerformRecast (`mode=1`, `drv_calm_00680`) | Seamless Interaction（与 05 互斥） | 107f 整段，禁止 VAD 切片；自然画质门控 `sharp_ratio >= 0.48 & deg_sharp >= 2.0` | 等待下载 |
| **合计** | **全 7 类** | **34,578** | — | — | Phase 1 合计 **21,078 条**；Phase 2 合计 **13,500 条** | — |

---

## 集群端执行清单（Phase 1：01 / 02 / 04 / 07）

- [ ] **1. 准备依赖仓库与权重**
  - 克隆 `VidDub` 并应用本仓库补丁：`git -C "$VIDDUB_ROOT" apply /path/to/patches/viddub_closed_ref_picker.patch`
  - 准备 `VidDub` 2-step 权重（`$VIDDUB_ROOT/weights/VidDub`、`Wan2.1-VACE-1.3B`、`whisper-small`）
  - 准备 `PerformRecast` 仓库及 `pretrained_weights/`（含 `insightface/models/buffalo_l`）
  - 准备 `mesh_pipeline` 仓库（`extract_mesh_v5.py` + `mouth_transfer.py` + SMIRK / DWPose 权重）
- [ ] **2. 从 HuggingFace 拉取并解压 Phase 1 输入数据**
  - 数据集仓库：`ghyggg/refiner-synth-v2-inputs`（Private，需 `HF_TOKEN`）
  - 运行 `python3 scripts/download_and_unpack.py --data-root "$DATA_ROOT" --workers 8`
  - 确认 `$DATA_ROOT/plans/` 下存在 `plan_01_07.jsonl`、`plan_02.jsonl`、`plan_04.jsonl`
- [ ] **3. 启动多卡批量生产（支持断点续跑）**
  - 按 `README.md` 设置环境变量并运行 `bash scripts/run_cluster.sh`
  - 注意：**单张 80GB GPU 最多跑 2 个 VidDub worker**（MediaPipe EGL 限制，跑 3 个及以上会触发 SIGKILL）；24~48GB 卡请设 `VIDDUB_PER_GPU=1`
  - 实时进度日志：`$OUT_ROOT/speed_per_500.log`（每 500 条记录一次耗时，格式为 `XX分XX秒`）
- [ ] **4. 核对 Phase 1 最终净有效计数**
  - 运行 `python3 scripts/verify_quotas.py --out-root "$OUT_ROOT"`
  - 验收标准：以同时存在 `meta.json` + `mesh_v6.npz` + `mesh_v6.mp4` 且不存在 `mesh_rejected.txt` 为准：
    - `01_表情退化` = **5,300**
    - `02_说话改说不同的话` = **7,358**
    - `04_说话改沉默` = **5,270**
    - `07_口型时间错位` = **3,150**
    - Phase 1 小计 = **21,078**

---

## Phase 2 待补内容（等 Seamless Interaction 下载完成后补充）

- [ ] 本地 600~800 个 `Seamless Interaction` tar 分片下载完成（`/ssd_data/ghy/datasets/seamless_interaction/tars/`）
- [ ] 切片提取 4,500 条 `03` 沉默聆听 GT + 9,000 条 `05/06` 纯非说话微笑 GT（静态裁切 512x512 @ 24fps 107f + 16kHz 真实音频，互斥划分）
- [ ] 将 `plan_03_05.jsonl`、`plan_06.jsonl`、Calm 驱动 `drv_calm_00680.mp4` 及 `seamless_shards/*.tar` 补传到 `ghyggg/refiner-synth-v2-inputs`
- [ ] 集群端追加运行 `03 / 05 / 06` + `mesh_v6`，并执行 `python3 scripts/verify_quotas.py --out-root "$OUT_ROOT" --export-manifest` 验收全部 **34,578 条**
