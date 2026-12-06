#!/usr/bin/env bash
# End-to-end 1-clip-per-category reproduction smoke test (generation + quality gates + mesh_v6).
# Verifies every available category produces gt.mp4, degraded.mp4, audio.wav, meta.json, mesh_v6.npz, mesh_v6.mp4.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_ROOT:?Set DATA_ROOT}"
: "${VIDDUB_ROOT:?Set VIDDUB_ROOT}"
: "${PR_ROOT:?Set PR_ROOT}"
MESH_ROOT="${MESH_ROOT:-$REPO_DIR/mesh_pipeline}"
PYTHON_GEN="${PYTHON_GEN:-python3}"
PYTHON_MESH="${PYTHON_MESH:-python3}"
GPU_ID="${GPU_ID:-0}"
SMOKE_OUT="${SMOKE_OUT:-/tmp/refiner_synth_v2_smoke}"

rm -rf "$SMOKE_OUT"
mkdir -p "$SMOKE_OUT/plans"

# Build 1-clip-per-category smoke plans from available plans in DATA_ROOT/plans
"$PYTHON_GEN" - <<PY
import json
from pathlib import Path

plans_dir = Path("$DATA_ROOT/plans")
smoke_dir = Path("$SMOKE_OUT/plans")

vd_rows, pr_rows = [], []
seen = set()
for fn in sorted(plans_dir.glob("plan_*.jsonl")):
    for line in open(fn, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        cat = r["category"]
        if cat in seen:
            continue
        # For 04, pick 12 candidates with best closed ref in case early ones fail the 107f closed-mouth gate
        if cat == "04_说话改沉默":
            if r.get("gt_min_3f", 1.0) > 0.04:
                continue
            if sum(1 for x in vd_rows if x["category"] == cat) >= 12:
                seen.add(cat)
                continue
            vd_rows.append(r)
            continue
        seen.add(cat)
        if r["engine"] == "viddub":
            vd_rows.append(r)
        else:
            pr_rows.append(r)

with open(smoke_dir / "smoke_vd.jsonl", "w", encoding="utf-8") as f:
    for r in vd_rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(smoke_dir / "smoke_pr.jsonl", "w", encoding="utf-8") as f:
    for r in pr_rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"Smoke plans ready: VidDub={len(vd_rows)} rows, PR={len(pr_rows)} rows, categories={sorted(seen)}")
PY

export DATA_ROOT VIDDUB_ROOT PR_ROOT MESH_ROOT
export INSIGHTFACE_ROOT="$PR_ROOT/pretrained_weights/insightface"
export FALLBACK_CALM_DRV="$DATA_ROOT/expr_drivers/drv_calm_00680.mp4"

echo "=== [1/3] Running VidDub smoke test on GPU $GPU_ID ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_GEN" "$REPO_DIR/workers/worker_viddub_v2.py" \
    --plan "$SMOKE_OUT/plans/smoke_vd.jsonl" --data-root "$DATA_ROOT" --out-root "$SMOKE_OUT" --shard-id 0 --num-shards 1

echo "=== [2/3] Running PerformRecast smoke test on GPU $GPU_ID ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_GEN" "$REPO_DIR/workers/worker_pr_v2.py" \
    --plan "$SMOKE_OUT/plans/smoke_pr.jsonl" --data-root "$DATA_ROOT" --out-root "$SMOKE_OUT" --shard-id 0 --num-shards 1

echo "=== [3/3] Running mesh_v6 smoke test on GPU $GPU_ID ==="
CUDA_VISIBLE_DEVICES="$GPU_ID" timeout 600 "$PYTHON_MESH" "$REPO_DIR/workers/worker_mesh_v6_v2.py" \
    --out-root "$SMOKE_OUT" --shard-id 0 --num-shards 1 --once

echo "=== Smoke Test Summary ==="
"$PYTHON_GEN" "$REPO_DIR/scripts/verify_quotas.py" --out-root "$SMOKE_OUT" --min-per-cat 1
