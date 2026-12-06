# Refiner 合成数据全量生产 TODO（全 7 类一键就绪）

总目标：**34,578 条净有效数据**（512x512, 24fps, 107 帧, 100% 真实音频, 必须同时通过质量门控、完成 `mesh_v6.npz` + `mesh_v6.mp4` 提取，并与 `all_stacked/` 预览严格一对一绑定）。

## 配额总表（锁定，不可改动）

| 类别 | 净有效目标 | 生成引擎 | 数据源 | 关键门控 / 分布 | 状态 |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `01_表情退化` | 5,300 | PerformRecast (`mode=1`, `INTER_LANCZOS4`) | VidDub 严格档 | 180 个视觉精选无遮挡强驱动；6 帧防糊 `sharp_ratio >= 0.48 & min_face >= 0.40 & mouth_patch_min >= 0.20 & deg_sharp >= 12.0` | **已上传 HF，可一键跑** |
| `02_说话改说不同的话` | 7,358 | VidDub 2-step (`contour`) | VidDub 严格档 | 16kHz 异人真实语音驱动 + inline SyncNet v2（`conf >= 2.0 & \|offset\| <= 3`） | **已上传 HF，可一键跑** |
| `03_沉默改说话` | 4,500 | PerformRecast (`mode=1`, `INTER_LANCZOS4`) | Seamless Interaction (`VAD=0`, Config 3a) | 28 个视觉精选正面说话驱动 + 防糊 + inline SyncNet v2（`conf >= 2.0 & \|offset\| <= 3`，含 1 次备选驱动重试） | **已上传 HF，可一键跑** |
| `04_说话改沉默` | 5,270 | VidDub 2-step (`box` + 3帧闭嘴补丁) | SyncNet 筛后 VividHead + VidDub 严格档（共 20,034 候选） | **硬门控 `inner/outer max <= 0.10 & med <= 0.07`**（严禁放宽）；不得使用 VidDub 标准档 | **已上传 HF，可一键跑** |
| `05_微笑改说话` | 4,500 | PerformRecast (`mode=1`, `INTER_LANCZOS4`) | Seamless Interaction (`VAD=0`, `val_p75>=0.42`) | 28 个视觉精选正面说话驱动；与 06 严格互斥；防糊 + inline SyncNet v2（含 1 次备选驱动重试） | **已上传 HF，可一键跑** |
| `06_微笑改沉默` | 4,500 | PerformRecast (`mode=1`, `INTER_LANCZOS4`, `drv_calm_00680`) | Seamless Interaction（与 05 互斥） | 107f 整段，禁止 VAD 切片；6 帧防糊 `sharp_ratio >= 0.48 & min_face >= 0.40 & deg_sharp >= 2.0` | **已上传 HF，可一键跑** |
| `07_口型时间错位` | 3,150 | PerformRecast (3D 17pt 嘴部偏移, `INTER_LANCZOS4`) | VidDub 严格档 | 偏移分布锁定：`±4-5f (20%) / ±6-12f (40%) / ±13-15f (40%)`（均匀打乱）；防糊门控同 01 | **已上传 HF，可一键跑** |
| **合计（全 7 类）** | **34,578** | — | — | 全部输入打包于 `ghyggg/refiner-synth-v2-inputs`（Public，54 文件，约 124.3 GB）；`mesh_v6` 为无 SMIRK 纯 MediaPipe + DWPose 闭嘴保护 + `\|yaw\| > 40°` 全程大侧脸拦截 | **全量就绪** |

---

## 集群端一键执行清单（全 7 类）

- [ ] **1. 一键安装依赖与权重**
  - 运行 `bash scripts/setup_all.sh`（自动克隆 `VidDub` 并打补丁 `patches/viddub_closed_ref_picker.patch`、克隆 `PerformRecast`、下载基础模型权重）
  - 本仓库已内置精简可移植 `mesh_pipeline/`，解包 HF 后自动将 `weights/mesh_v6_weights.tar` 内的权重解压到 `mesh_pipeline/weights/`
- [ ] **2. 从 HuggingFace 拉取并解压全 7 类输入数据（Public 仓库，无需 token）**
  - 数据集仓库：`https://huggingface.co/datasets/ghyggg/refiner-synth-v2-inputs`
  - 运行 `python3 scripts/download_and_unpack.py --data-root "$DATA_ROOT" --workers 8`
  - 确认 `$DATA_ROOT/plans/` 下存在全部 6 个 plan：`plan_01_07.jsonl`、`plan_02.jsonl`、`plan_03.jsonl`、`plan_04.jsonl`、`plan_05.jsonl`、`plan_06.jsonl`，以及 `$DATA_ROOT/expr_drivers/drv_calm_00680.mp4`
- [ ] **3. 运行 7/7 端到端冒烟自检（每类生成 1 条 + 过门控 + 提 `mesh_v6`）**
  - 运行 `bash scripts/smoke_test.sh`
  - 确认 7 类全部产出 `gt.mp4`、`degraded.mp4`、`audio.wav`、`meta.json`、`mesh_v6.npz`、`mesh_v6.mp4`
- [ ] **4. 启动多卡全量生产（支持断点续跑）**
  - 按 `README.md` 设置环境变量并运行 `bash scripts/run_cluster.sh`
  - 注意：**单张 80GB GPU 最多跑 2 个 VidDub worker**（MediaPipe EGL 限制）；24-48GB 卡请设 `VIDDUB_PER_GPU=1`
  - 实时进度日志：`$OUT_ROOT/speed_per_500.log`
- [ ] **5. 核对最终 34,578 净有效配额并导出 manifest**
  - 运行 `python3 scripts/verify_quotas.py --out-root "$OUT_ROOT" --export-manifest`
  - 验收标准：每条同时存在 `meta.json` + `mesh_v6.npz` + `mesh_v6.mp4` + `all_stacked/` 预览且无 `mesh_rejected.txt`，7 类合计 **34,578**。
