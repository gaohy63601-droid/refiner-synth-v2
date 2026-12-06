#!/usr/bin/env bash
# One-click dependency & weight setup for Codex / cluster deployment.
#
# Usage:
#   export WORKSPACE_ROOT=/data/refiner_workspace
#   export DATA_ROOT=/data/refiner_inputs
#   export PYTHON_GEN=/path/to/viddub_pr_env/bin/python
#   bash scripts/setup_all.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="${DEPS_DIR:-${WORKSPACE_ROOT:-$REPO_DIR/third_party}}"
DATA_ROOT="${DATA_ROOT:-$REPO_DIR/data_inputs}"
PYTHON_GEN="${PYTHON_GEN:-python3}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --deps-dir|--workspace-root)
            WORKSPACE_ROOT="$2"
            shift 2
            ;;
        --data-root)
            DATA_ROOT="$2"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

mkdir -p "$WORKSPACE_ROOT"

# 1. Clone VidDub @ pinned commit + apply 04 contiguous closed-ref patch
VIDDUB_ROOT="$WORKSPACE_ROOT/VidDub"
if [ ! -d "$VIDDUB_ROOT/.git" ]; then
    git clone https://github.com/LAW1223/VidDub.git "$VIDDUB_ROOT"
fi
git -C "$VIDDUB_ROOT" fetch --all --tags || true
git -C "$VIDDUB_ROOT" checkout f6e369da198ac47dd8fbd5fab7b52677e46816f8
if ! git -C "$VIDDUB_ROOT" apply --reverse --check "$REPO_DIR/patches/viddub_closed_ref_picker.patch" 2>/dev/null; then
    git -C "$VIDDUB_ROOT" apply "$REPO_DIR/patches/viddub_closed_ref_picker.patch"
    echo "[OK] Applied viddub_closed_ref_picker.patch"
else
    echo "[OK] viddub_closed_ref_picker.patch already applied"
fi

# 2. Download VidDub weights (2-step Student + Wan2.1-VACE-1.3B + whisper-small)
"$PYTHON_GEN" - <<PY
from pathlib import Path
from huggingface_hub import snapshot_download

wroot = Path("$VIDDUB_ROOT/weights")
wroot.mkdir(parents=True, exist_ok=True)
downloads = [
    ("LAW1223/VidDub", wroot / "VidDub"),
    ("Wan-AI/Wan2.1-VACE-1.3B", wroot / "Wan2.1-VACE-1.3B"),
    ("openai/whisper-small", wroot / "whisper-small"),
]
for repo_id, dst in downloads:
    if not dst.exists() or not any(dst.iterdir()):
        print(f"Downloading {repo_id} -> {dst} ...", flush=True)
        snapshot_download(repo_id=repo_id, local_dir=str(dst))
    else:
        print(f"[OK] {dst} already present", flush=True)
PY

# 3. Clone PerformRecast @ pinned commit + download pretrained weights
PR_ROOT="$WORKSPACE_ROOT/PerformRecast"
if [ ! -d "$PR_ROOT/.git" ]; then
    git clone https://github.com/youku-aigc/PerformRecast.git "$PR_ROOT"
fi
git -C "$PR_ROOT" checkout 0206abf3ba9e5b1eaa3cdc584879d5fa20d6a0b4
if [ ! -d "$PR_ROOT/pretrained_weights/liveportrait" ] && [ ! -d "$PR_ROOT/pretrained_weights/insightface" ]; then
    "$PYTHON_GEN" - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Youku-AIGC/PerformRecast", local_dir="$PR_ROOT/pretrained_weights")
PY
fi

# 4. Ensure key Python dependencies are installed (assumes base PyTorch + CUDA is already installed in PYTHON_GEN)
"$PYTHON_GEN" -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'" || {
    echo "ERROR: Please run setup_all.sh with a Python environment that has PyTorch + CUDA installed." >&2
    exit 1
}
for pkg_mod in "python_speech_features:python_speech_features" "mediapipe:mediapipe" "diffusers:diffusers" "onnxruntime:onnxruntime-gpu"; do
    mod="${pkg_mod%%:*}"
    pip_name="${pkg_mod##*:}"
    "$PYTHON_GEN" -c "import ${mod}" 2>/dev/null || "$PYTHON_GEN" -m pip install -q "${pip_name}"
done

# 5. Link mesh_pipeline weights unpacked from HF (weights/mesh_v6_weights.tar)
if [ -d "$DATA_ROOT/mesh_pipeline_weights" ] && [ ! -e "$REPO_DIR/mesh_pipeline/weights" ]; then
    ln -s "$DATA_ROOT/mesh_pipeline_weights" "$REPO_DIR/mesh_pipeline/weights"
    echo "[OK] Linked mesh_pipeline/weights -> $DATA_ROOT/mesh_pipeline_weights"
fi

echo "=== SETUP COMPLETE ==="
echo "Export these before running scripts/smoke_test.sh or scripts/run_cluster.sh:"
echo "  export DATA_ROOT='$DATA_ROOT'"
echo "  export VIDDUB_ROOT='$VIDDUB_ROOT'"
echo "  export PR_ROOT='$PR_ROOT'"
echo "  export MESH_ROOT='$REPO_DIR/mesh_pipeline'"
