# Refiner Synth v2 — Cluster Production Package

用于多卡集群批量生成 Refiner 训练所需的 7 类面部退化合成数据（512x512, 24fps, 107 帧, 真实音频 + `mesh_v6`）。

详细配额、门控规则及 Phase 1 / Phase 2 清单见 [TODO.md](./TODO.md)。

## 目录结构

```text
.
├── README.md
├── TODO.md                             # 全量配额表、质量门控与集群执行清单
├── patches/
│   └── viddub_closed_ref_picker.patch  # VidDub 04 连续3帧闭嘴+最清晰参考帧补丁（必须应用）
├── workers/
│   ├── worker_viddub_v2.py             # 02 / 03 / 04 / 05 生成与门控（支持断点续跑、自动按配额停机）
│   ├── worker_pr_v2.py                 # 01 / 06 / 07 生成与防糊门控（支持断点续跑、自动按配额停机）
│   ├── worker_mesh_v6_v2.py            # GT mesh_v6 提取 + 单人脸/防遮挡硬门控
│   └── track_every_100.py              # 每 500 条进度与耗时监控
└── scripts/
    ├── download_and_unpack.py          # 从 HF 并行拉取并解压 tar 分片到 DATA_ROOT
    ├── run_cluster.sh                  # 自动检测多卡并拉起 tmux 生产集群
    └── verify_quotas.py                # 按 meta.json + mesh_v6.npz 核对净有效数量并导出 manifest
```

## 快速开始（Phase 1: 01 / 02 / 04 / 07）

### 1. 应用 VidDub 补丁（仅一次）

```bash
git -C "$VIDDUB_ROOT" apply "$(pwd)/patches/viddub_closed_ref_picker.patch"
```

该补丁仅修改 `viddub/full_context/inference.py`：在静音音频输入时，将参考帧选择从单帧 `nanargmin` 升级为“连续 3 帧滚动最大开口最小 + 清晰度最高”的闭嘴参考帧。

### 2. 下载并解压 HF 输入数据

```bash
export HF_TOKEN="<your_hf_token>"
python3 scripts/download_and_unpack.py \
  --repo-id ghyggg/refiner-synth-v2-inputs \
  --data-root /data/refiner_inputs \
  --workers 8
```

解压后目录结构：
- `/data/refiner_inputs/plans/plan_01_07.jsonl`
- `/data/refiner_inputs/plans/plan_02.jsonl`
- `/data/refiner_inputs/plans/plan_04.jsonl`
- `/data/refiner_inputs/viddub_videos/...`
- `/data/refiner_inputs/vividhead_04/...`

### 3. 一键拉起多卡批量生产

```bash
export DATA_ROOT=/data/refiner_inputs
export OUT_ROOT=/data/refiner_synth_v2_out
export VIDDUB_ROOT=/path/to/VidDub
export PR_ROOT=/path/to/PerformRecast
export MESH_ROOT=/path/to/mesh_pipeline
export PYTHON_GEN=/path/to/viddub_pr_env/bin/python
export PYTHON_MESH=/path/to/mesh_env/bin/python
export VIDDUB_PER_GPU=2   # 80GB 卡填 2，24~48GB 卡填 1

bash scripts/run_cluster.sh
```

所有 worker 均为原子提交（先写 `gt.mp4` / `degraded.mp4` / `audio.wav`，最后原子重命名 `meta.json`），中断后直接重新运行 `run_cluster.sh` 即可断点续跑。

### 4. 监控与验收

```bash
# 查看每 500 条实时耗时
tail -f "$OUT_ROOT/speed_per_500.log"

# 核对最终净有效数（以同时完成 meta.json + mesh_v6.npz 且未被 mesh_rejected 为准）
python3 scripts/verify_quotas.py --out-root "$OUT_ROOT" --export-manifest
```

## 单条输出格式

每个有效样本目录 `$OUT_ROOT/<category>/<sample_id>/` 包含：
- `gt.mp4`：512x512 @ 24fps, 107 帧, 16kHz 真实音频
- `degraded.mp4`：对应退化视频（与 GT 帧对齐）
- `audio.wav`：16kHz mono 真实音频
- `meta.json`：完整元信息与门控指标
- `mesh_v6.npz` / `mesh_v6.mp4`：GT 人脸 mesh_v6 特征与可视化
- `$OUT_ROOT/all_stacked/*.mp4`：512x1024 上下拼接人工抽检预览
