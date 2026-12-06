# Refiner Synth v2 — 全 7 类合成数据一键复现与多卡生产包

本仓库用于从 0 开始一键搭建环境、拉取 HuggingFace 公开输入数据、跑通 7/7 冒烟验收，并在多卡集群上批量生产 **34,578 条净有效** Refiner 训练样本（512x512, 24fps, 107 帧, 100% 真实音频, 含 `mesh_v6.npz` + `mesh_v6.mp4` + `all_stacked/` 对比预览）。

- **代码仓库（Public）**：`https://github.com/gaohy63601-droid/refiner-synth-v2`
- **输入数据仓库（Public，无需 HF_TOKEN）**：`https://huggingface.co/datasets/ghyggg/refiner-synth-v2-inputs`（54 个文件，约 124.3 GB，包含全 7 类已清洗去墨镜 GT 源、驱动源、6 份 `plans/*.jsonl`、`syncnet_v2.model` 及 `mesh_v6` 权重）
- **配额与门控细则**：见 [TODO.md](./TODO.md)

---

## 给 Codex / 集群操作员的一键执行步骤（从 0 到 34,578）

### Step 0：准备目录与环境变量

```bash
export WORK_ROOT=/data/refiner_work          # 至少预留 500 GB 可用磁盘
export REPO_DIR="$WORK_ROOT/refiner-synth-v2"
export DEPS_DIR="$WORK_ROOT/third_party"     # 存放 VidDub / PerformRecast 源码与权重
export DATA_ROOT="$WORK_ROOT/inputs"         # HF 解包后的全 7 类输入数据
export OUT_ROOT="$WORK_ROOT/refiner_synth_v2_out"
mkdir -p "$WORK_ROOT" "$DEPS_DIR" "$DATA_ROOT" "$OUT_ROOT"
```

### Step 1：克隆本仓库

```bash
git clone https://github.com/gaohy63601-droid/refiner-synth-v2.git "$REPO_DIR"
cd "$REPO_DIR"
```

### Step 2：一键安装依赖、打补丁并拉取基础模型权重

```bash
bash scripts/setup_all.sh --deps-dir "$DEPS_DIR"
```

该脚本会自动完成：
1. 克隆 `VidDub` 并应用 `patches/viddub_closed_ref_picker.patch`（`04` 连续 3 帧闭嘴最清晰参考帧补丁，必须应用）；
2. 克隆 `PerformRecast` 并准备 `pretrained_weights/`（含 `insightface/models/buffalo_l`）；
3. 检测基础 PyTorch + CUDA 环境并自动补装缺失的 `python_speech_features`、`mediapipe`、`diffusers`、`onnxruntime-gpu` 等依赖（前置需在当前 Python 环境中已安装与集群驱动匹配的 PyTorch + CUDA 与 `ffmpeg`）。

> 若集群已有现成 Python 环境，只需设置 `PYTHON_GEN`、`PYTHON_MESH`、`VIDDUB_ROOT`、`PR_ROOT` 指向对应路径，并确保已执行：
> `git -C "$VIDDUB_ROOT" apply "$REPO_DIR/patches/viddub_closed_ref_picker.patch"`

### Step 3：从 HuggingFace 一键下载并解压全 7 类输入与 `mesh_v6` 权重

```bash
python3 scripts/download_and_unpack.py \
  --repo-id ghyggg/refiner-synth-v2-inputs \
  --data-root "$DATA_ROOT" \
  --workers 8
```

脚本会自动完成：
1. 拉取全部文件并并行解包所有 `.tar` 分片到 `$DATA_ROOT/`（`viddub_videos/`、`vividhead_04/`、`seamless_gt/`、`mesh_pipeline_weights/`）；
2. 复制全部 6 份已完成去墨镜与 GT SyncNet 预筛的计划到 `$DATA_ROOT/plans/`（`plan_01_07.jsonl`、`plan_02.jsonl`、`plan_03.jsonl`、`plan_04.jsonl`、`plan_05.jsonl`、`plan_06.jsonl`）、`drv_calm_00680.mp4` 到 `$DATA_ROOT/expr_drivers/`，以及 `syncnet_v2.model` 到 `$DATA_ROOT/weights/`；
3. 自动软链 `$REPO_DIR/mesh_pipeline/weights -> $DATA_ROOT/mesh_pipeline_weights`。

**验收检查**：确认 `$DATA_ROOT/plans/` 下 6 个 `.jsonl` 齐全、`$DATA_ROOT/weights/syncnet_v2.model` 存在、`$REPO_DIR/mesh_pipeline/weights/tris.npy` 存在。

### Step 4：运行 7/7 端到端冒烟自检（每类生成 1 条 + 门控 + `mesh_v6`）

```bash
export VIDDUB_ROOT="$DEPS_DIR/VidDub"
export PR_ROOT="$DEPS_DIR/PerformRecast"
export MESH_ROOT="$REPO_DIR/mesh_pipeline"
export PYTHON_GEN="$(which python3)"
export PYTHON_MESH="$(which python3)"
export GPU_ID=0

bash scripts/smoke_test.sh
```

**验收标准**：退出码为 0，末尾 `verify_quotas.py` 表格中 **7 类均出现 `Meta >= 1` 且 `MeshV6 >= 1`**，无任何报错。

### Step 5：一键启动多卡全量生产（支持断点续跑）

```bash
export VIDDUB_PER_GPU=2   # 80GB 卡填 2（MediaPipe EGL 限制严禁超过 2）；24-48GB 卡填 1
bash scripts/run_cluster.sh
```

- 自动检测全部可用 GPU，在 `tmux` 会话 `refiner_synth` 中并行拉起 `01/07`、`02`、`03`、`04`、`05`、`06` 生成 worker + `mesh_v6` worker + 速度监控。
- **内置在线 SyncNet v2 门控（一步到位，无需二次回筛）**：
  - **GT 侧**：HF 上的 `plan_04.jsonl` 已在上传前用 SyncNet v2（`conf >= 2.0 & |offset| <= 3`）全量筛除低同步 VividHead 样本并用 VidDub strict 补齐；其余说话 GT（`01/02/07`）均来自上游已筛过的 VidDub strict；
  - **生成侧**：`worker_viddub_v2.py`（`02`）与 `worker_pr_v2.py`（`03 / 05`）启动时自动加载 `$DATA_ROOT/weights/syncnet_v2.model`（仅占约 0.25 GB 显存、0.15s/条），每生成一条立即对照驱动音频计算 SyncNet `conf` 和 `offset`；凡 `conf < 2.0` 或 `|offset| > 3` 立即丢弃并顺延下一条，通过者写入 `meta.json` 的 `syncnet_conf / syncnet_offset / syncnet_dist` 字段。
  - 因此集群只需运行一遍 `run_cluster.sh`，产出的即全部为最终通过防糊、闭嘴、SyncNet 与 `mesh_v6` 全部门控的净有效样本，**无需跑完后再单独执行过滤脚本**。
- 所有 worker 均原子提交 `meta.json`，中断后直接重跑 `bash scripts/run_cluster.sh` 即可无缝续跑，达标后自动停机。
- 查看实时进度：`tail -f "$OUT_ROOT/speed_per_500.log"` 或 `tmux attach -t refiner_synth`。

### Step 6：全量配额验收、缺口补跑与导出 Manifest

```bash
python3 scripts/verify_quotas.py --out-root "$OUT_ROOT" --export-manifest
```

**若 `verify_quotas.py` 显示任意类 `Gap > 0`（或 `MeshV6 < Meta`）如何处理**：
1. **`MeshV6 < Meta`**：说明 `mesh_v6` 还在滞后提取中，等待 `tmux` 中的 `mesh_*` 跑完即可。
2. **所有 `mesh_*` 均已空闲但某类 `Gap > 0`**（因 `mesh_v6` 拦截了少量异常样本导致净有效数略少于目标）：**不要删除带 `mesh_rejected.txt` 的目录**，直接重新运行一次 `bash scripts/run_cluster.sh` 即可断点补跑——worker 会永久跳过已有 `meta.json` / `mesh_rejected.txt` 的样本，自动从 plan 中往后取新 GT 补齐缺口，直到 7 类全部 `Gap == 0`。
3. **全部 `Gap == 0` 达标后**：以 `verify_quotas.py --export-manifest` 导出的清单作为最终有效训练集；被拦截的目录（含 `mesh_rejected.txt`）不包含在清单中，如需释放空间可统一清理带 `mesh_rejected.txt` 的目录及其对应 `all_stacked/` 预览。

**最终交付标准**（同时存在 `meta.json` + `mesh_v6.npz` + `mesh_v6.mp4` + `all_stacked/` 预览且无 `mesh_rejected.txt`）：
- `01_表情退化` = **5,300**
- `02_说话改说不同的话` = **7,358**
- `03_沉默改说话` = **4,500**
- `04_说话改沉默` = **5,270**
- `05_微笑改说话` = **4,500**
- `06_微笑改沉默` = **4,500**
- `07_口型时间错位` = **3,150**
- **合计 = 34,578**

---

## 单条输出目录结构

每条有效样本位于 `$OUT_ROOT/<category>/<sample_id>/`：
- `gt.mp4`：512x512 @ 24fps, 107 帧, 16kHz 真实音频
- `degraded.mp4`：对应退化视频（与 GT 逐帧对齐）
- `audio.wav`：16kHz mono 真实音频
- `meta.json`：完整元信息、质检门控指标与 `stacked_mp4` 路径
- `mesh_v6.npz` / `mesh_v6.mp4`：GT 人脸 3D `mesh_v6` 特征与可视化
- `$OUT_ROOT/all_stacked/*.mp4`：512x1024 上下拼接人工抽检预览（与 `meta.json` 严格一对一绑定）
