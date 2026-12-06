#!/usr/bin/env bash
# Launch ALL 7 categories (01-07 + mesh_v6 + speed monitor) across all available GPUs in tmux.
#
# Required env vars:
#   DATA_ROOT    : unpacked HF dataset directory (contains plans/, viddub_videos/, vividhead_04/, seamless_gt/, expr_drivers/)
#   OUT_ROOT     : output directory for synthesized clips
#   VIDDUB_ROOT  : path to patched VidDub repo (with weights/VidDub)
#   PR_ROOT      : path to PerformRecast repo (with pretrained_weights/)
#   MESH_ROOT    : path to mesh_pipeline repo (extract_mesh_v5.py + mouth_transfer.py)
#   PYTHON_GEN   : python binary for VidDub + PerformRecast
#   PYTHON_MESH  : python binary for mesh_v6 (MediaPipe + DWPose)
#
# Optional env vars:
#   TMUX_SESSION : default "refiner_synth"
#   VIDDUB_PER_GPU : workers per 80GB GPU (default 2; use 1 on 24-48GB GPUs)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_ROOT:?Set DATA_ROOT}"
: "${OUT_ROOT:?Set OUT_ROOT}"
: "${VIDDUB_ROOT:?Set VIDDUB_ROOT}"
: "${PR_ROOT:?Set PR_ROOT}"
: "${MESH_ROOT:?Set MESH_ROOT}"
PYTHON_GEN="${PYTHON_GEN:-python3}"
PYTHON_MESH="${PYTHON_MESH:-python3}"
TMUX_SESSION="${TMUX_SESSION:-refiner_synth}"
VIDDUB_PER_GPU="${VIDDUB_PER_GPU:-2}"

mkdir -p "$OUT_ROOT"
N_GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if [ "$N_GPUS" -lt 1 ]; then
    echo "ERROR: No GPUs detected via nvidia-smi" >&2
    exit 1
fi
echo "Detected $N_GPUS GPUs. Launching tmux session '$TMUX_SESSION'..."

tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
tmux new-session -d -s "$TMUX_SESSION" -n monitor \
    "OUT_ROOT='$OUT_ROOT' '$PYTHON_GEN' '$REPO_DIR/workers/track_every_100.py'"

# Split GPUs across all 7 categories (on 8 GPUs: 0,1->04; 2,3->02; 4->03; 5,6,7->PR 01+07/05/06; mesh_v6 shares lightly)
if [ "$N_GPUS" -ge 8 ]; then
    GPUS_04=(0 1)
    GPUS_02=(2 3)
    GPUS_03=(4)
    GPUS_PR=(5 6 7)
    GPUS_05=(5 6)
    GPUS_06=(6 7)
    GPUS_MESH=(0 2 4 6)
elif [ "$N_GPUS" -ge 4 ]; then
    GPUS_04=(0)
    GPUS_02=(1)
    GPUS_03=(2)
    GPUS_PR=(3)
    GPUS_05=(2 3)
    GPUS_06=(3)
    GPUS_MESH=(0 2)
elif [ "$N_GPUS" -ge 2 ]; then
    GPUS_04=(0)
    GPUS_02=(1)
    GPUS_03=(0)
    GPUS_PR=(1)
    GPUS_05=(0)
    GPUS_06=(1)
    GPUS_MESH=(0 1)
else
    GPUS_04=(0)
    GPUS_02=(0)
    GPUS_03=(0)
    GPUS_PR=(0)
    GPUS_05=(0)
    GPUS_06=(0)
    GPUS_MESH=(0)
fi

ENV_EXPORT="export DATA_ROOT='$DATA_ROOT' OUT_ROOT='$OUT_ROOT' VIDDUB_ROOT='$VIDDUB_ROOT' PR_ROOT='$PR_ROOT' MESH_ROOT='$MESH_ROOT' INSIGHTFACE_ROOT='$PR_ROOT/pretrained_weights/insightface' FALLBACK_CALM_DRV='$DATA_ROOT/expr_drivers/drv_calm_00680.mp4'"

# 1. Launch 04 (VidDub silence)
TOTAL_04=$(( ${#GPUS_04[@]} * VIDDUB_PER_GPU ))
sid=0
for g in "${GPUS_04[@]}"; do
    for ((k=0; k<VIDDUB_PER_GPU; k++)); do
        tmux new-window -d -t "$TMUX_SESSION" -n "vd04_${sid}" \
            "$ENV_EXPORT && CUDA_VISIBLE_DEVICES=$g '$PYTHON_GEN' '$REPO_DIR/workers/worker_viddub_v2.py' --plan '$DATA_ROOT/plans/plan_04.jsonl' --data-root '$DATA_ROOT' --out-root '$OUT_ROOT' --shard-id $sid --num-shards $TOTAL_04"
        sid=$((sid + 1))
    done
done

# 2. Launch 02 (VidDub diff-speech)
TOTAL_02=$(( ${#GPUS_02[@]} * VIDDUB_PER_GPU ))
sid=0
for g in "${GPUS_02[@]}"; do
    for ((k=0; k<VIDDUB_PER_GPU; k++)); do
        tmux new-window -d -t "$TMUX_SESSION" -n "vd02_${sid}" \
            "$ENV_EXPORT && CUDA_VISIBLE_DEVICES=$g '$PYTHON_GEN' '$REPO_DIR/workers/worker_viddub_v2.py' --plan '$DATA_ROOT/plans/plan_02.jsonl' --data-root '$DATA_ROOT' --out-root '$OUT_ROOT' --shard-id $sid --num-shards $TOTAL_02"
        sid=$((sid + 1))
    done
done

# 3. Launch 03 (PerformRecast LANCZOS4 full-face Seamless silence -> speaking, 28 curated clean frontal drivers)
TOTAL_03=${#GPUS_03[@]}
sid=0
if [ -f "$DATA_ROOT/plans/plan_03.jsonl" ]; then
    for g in "${GPUS_03[@]}"; do
        tmux new-window -d -t "$TMUX_SESSION" -n "pr03_${sid}" \
            "$ENV_EXPORT && CUDA_VISIBLE_DEVICES=$g '$PYTHON_GEN' '$REPO_DIR/workers/worker_pr_v2.py' --plan '$DATA_ROOT/plans/plan_03.jsonl' --data-root '$DATA_ROOT' --out-root '$OUT_ROOT' --shard-id $sid --num-shards $TOTAL_03"
        sid=$((sid + 1))
    done
fi

# 4. Launch 01 + 07 (PerformRecast LANCZOS4, 2 workers per GPU, ~3GB VRAM each)
PR_PER_GPU=2
TOTAL_PR=$(( ${#GPUS_PR[@]} * PR_PER_GPU ))
sid=0
for g in "${GPUS_PR[@]}"; do
    for ((k=0; k<PR_PER_GPU; k++)); do
        tmux new-window -d -t "$TMUX_SESSION" -n "pr_${sid}" \
            "$ENV_EXPORT && CUDA_VISIBLE_DEVICES=$g '$PYTHON_GEN' '$REPO_DIR/workers/worker_pr_v2.py' --plan '$DATA_ROOT/plans/plan_01_07.jsonl' --data-root '$DATA_ROOT' --out-root '$OUT_ROOT' --shard-id $sid --num-shards $TOTAL_PR"
        sid=$((sid + 1))
    done
done

# 5. Launch 05 (PerformRecast LANCZOS4 full-face Seamless smile -> speaking, 28 curated clean frontal drivers)
TOTAL_05=${#GPUS_05[@]}
sid=0
if [ -f "$DATA_ROOT/plans/plan_05.jsonl" ]; then
    for g in "${GPUS_05[@]}"; do
        tmux new-window -d -t "$TMUX_SESSION" -n "pr05_${sid}" \
            "$ENV_EXPORT && CUDA_VISIBLE_DEVICES=$g '$PYTHON_GEN' '$REPO_DIR/workers/worker_pr_v2.py' --plan '$DATA_ROOT/plans/plan_05.jsonl' --data-root '$DATA_ROOT' --out-root '$OUT_ROOT' --shard-id $sid --num-shards $TOTAL_05"
        sid=$((sid + 1))
    done
fi

# 6. Launch 06 (PerformRecast LANCZOS4 Seamless smile -> calm silence)
TOTAL_06=${#GPUS_06[@]}
sid=0
if [ -f "$DATA_ROOT/plans/plan_06.jsonl" ]; then
    for g in "${GPUS_06[@]}"; do
        tmux new-window -d -t "$TMUX_SESSION" -n "pr06_${sid}" \
            "$ENV_EXPORT && CUDA_VISIBLE_DEVICES=$g '$PYTHON_GEN' '$REPO_DIR/workers/worker_pr_v2.py' --plan '$DATA_ROOT/plans/plan_06.jsonl' --data-root '$DATA_ROOT' --out-root '$OUT_ROOT' --shard-id $sid --num-shards $TOTAL_06"
        sid=$((sid + 1))
    done
fi

# 7. Launch mesh_v6 (lightweight ~1.5GB VRAM each)
TOTAL_MESH=${#GPUS_MESH[@]}
sid=0
for g in "${GPUS_MESH[@]}"; do
    tmux new-window -d -t "$TMUX_SESSION" -n "mesh_${sid}" \
        "$ENV_EXPORT && CUDA_VISIBLE_DEVICES=$g '$PYTHON_MESH' '$REPO_DIR/workers/worker_mesh_v6_v2.py' --out-root '$OUT_ROOT' --shard-id $sid --num-shards $TOTAL_MESH"
    sid=$((sid + 1))
done

echo "Launched: ${TOTAL_04}x vd04, ${TOTAL_02}x vd02, ${TOTAL_03}x vd03, ${TOTAL_PR}x pr(01+07), ${TOTAL_05}x pr05, ${TOTAL_06}x pr06, ${TOTAL_MESH}x mesh_v6 + monitor."
echo "Attach with: tmux attach -t $TMUX_SESSION"
echo "Progress log: $OUT_ROOT/speed_per_500.log"
