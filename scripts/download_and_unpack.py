#!/usr/bin/env python3
"""Download all 7 categories (01-07) plans, expr_drivers, weights, and tar shards from HuggingFace and unpack into DATA_ROOT."""
import argparse
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import snapshot_download


def _unpack_one(tar_path: Path, data_root: Path) -> str:
    marker = data_root / ".unpacked" / f"{tar_path.name}.done"
    if marker.exists():
        return f"skip {tar_path.name}"
    with tarfile.open(tar_path, "r") as tf:
        tf.extractall(path=data_root)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("ok\n", encoding="utf-8")
    return f"unpacked {tar_path.name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="ghyggg/refiner-synth-v2-inputs")
    ap.add_argument("--data-root", required=True, help="Target directory where plans/ and videos will be unpacked")
    ap.add_argument("--cache-dir", default=None, help="Optional HF download directory (defaults to <data-root>/_hf_cache)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--allow-patterns", nargs="*", default=None, help="Optional subset, e.g. plans/* viddub_shards/*")
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    dl_dir = Path(args.cache_dir).resolve() if args.cache_dir else (data_root / "_hf_download")

    print(f"Downloading {args.repo_id} -> {dl_dir} ...", flush=True)
    local_dir = Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(dl_dir),
            token=args.token,
            allow_patterns=args.allow_patterns,
            max_workers=args.workers,
        )
    )

    # Copy plans, expr_drivers, and weights directly into DATA_ROOT
    for sub in ("plans", "expr_drivers", "weights"):
        src_sub = local_dir / sub
        if src_sub.exists():
            dst_sub = data_root / sub
            dst_sub.mkdir(parents=True, exist_ok=True)
            for f in src_sub.iterdir():
                if f.is_file():
                    (dst_sub / f.name).write_bytes(f.read_bytes())
            print(f"Copied {sub}/ -> {dst_sub}", flush=True)

    # Unpack all tar shards in parallel (skip performrecast_weights.tar which setup_all.sh unpacks into PR_ROOT)
    tars = sorted(t for t in local_dir.rglob("*.tar") if t.name != "performrecast_weights.tar")
    print(f"Found {len(tars)} tar shards to unpack into {data_root} ...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_unpack_one, t, data_root) for t in tars]
        for idx, fut in enumerate(as_completed(futs), 1):
            print(f"[{idx:03d}/{len(tars):03d}] {fut.result()}", flush=True)

    # Link unpacked mesh_pipeline_weights into repo's mesh_pipeline/weights automatically
    unpacked_mw = data_root / "mesh_pipeline_weights"
    repo_mw = Path(__file__).resolve().parent.parent / "mesh_pipeline" / "weights"
    if unpacked_mw.exists() and not repo_mw.exists():
        repo_mw.parent.mkdir(parents=True, exist_ok=True)
        repo_mw.symlink_to(unpacked_mw)
        print(f"Linked {repo_mw} -> {unpacked_mw}", flush=True)

    print("ALL DATA READY in", data_root, flush=True)


if __name__ == "__main__":
    main()
