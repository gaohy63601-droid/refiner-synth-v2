#!/usr/bin/env python3
"""Verify net valid clip counts (all required media + mesh_v6 + stacked preview, excluding mesh_rejected.txt)
against the locked 34,578 quotas and export unified manifest_verified.jsonl."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

QUOTAS = {
    "01_表情退化": 5300,
    "02_说话改说不同的话": 7358,
    "03_沉默改说话": 4500,
    "04_说话改沉默": 5270,
    "05_微笑改说话": 4500,
    "06_微笑改沉默": 4500,
    "07_口型时间错位": 3150,
}

REQUIRED_FILES = ("meta.json", "gt.mp4", "degraded.mp4", "audio.wav")


def _is_nonempty(p: Path) -> bool:
    return p.is_file() and p.stat().st_size > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.environ.get("OUT_ROOT", "./refiner_synth_v2_out"))
    ap.add_argument("--export-manifest", action="store_true", help="Write verified manifest_verified.jsonl to out-root (exits 1 if any Gap > 0)")
    ap.add_argument("--min-per-cat", type=int, default=0, help="Require at least N complete samples per category (exits 1 otherwise, useful for smoke tests)")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    total_meta = total_v6 = total_rej = total_target = 0
    verified_records = []
    any_gap = False
    below_min = False

    print(f"{'Category':22s} | {'Target':>6s} | {'Meta':>6s} | {'MeshV6':>6s} | {'Rej':>5s} | {'Gap':>6s}")
    print("-" * 70)
    for cat, target in QUOTAS.items():
        cdir = out_root / cat
        n_meta = n_v6 = n_rej = 0
        cat_records = []
        if cdir.exists():
            for d in sorted(cdir.iterdir()):
                if not d.is_dir():
                    continue
                if (d / "mesh_rejected.txt").exists():
                    n_rej += 1
                    continue
                if all(_is_nonempty(d / fn) for fn in REQUIRED_FILES):
                    n_meta += 1
                    if _is_nonempty(d / "mesh_v6.npz") and _is_nonempty(d / "mesh_v6.mp4"):
                        try:
                            _mz = np.load(str(d / "mesh_v6.npz"))
                            if "version" not in _mz or str(_mz["version"]) != "v6_nosmirk_dw2":
                                continue
                        except Exception:
                            continue
                        try:
                            stk_str = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("stacked_mp4", "")
                        except Exception:
                            stk_str = ""
                        stk_ok = bool(stk_str) and _is_nonempty(Path(stk_str))
                        if not stk_ok:
                            continue
                        n_v6 += 1
                        if args.export_manifest and len(cat_records) < target:
                            cat_records.append({
                                "sample_id": d.name,
                                "category": cat,
                                "dir": str(d),
                                "gt_mp4": str(d / "gt.mp4"),
                                "degraded_mp4": str(d / "degraded.mp4"),
                                "audio_wav": str(d / "audio.wav"),
                                "mesh_v6_npz": str(d / "mesh_v6.npz"),
                                "mesh_v6_mp4": str(d / "mesh_v6.mp4"),
                                "stacked_mp4": stk_str,
                            })
        verified_records.extend(cat_records)
        gap = max(0, target - n_v6)
        if gap > 0:
            any_gap = True
        if args.min_per_cat > 0 and n_v6 < args.min_per_cat:
            below_min = True
        total_meta += n_meta
        total_v6 += n_v6
        total_rej += n_rej
        total_target += target
        print(f"{cat:22s} | {target:6d} | {n_meta:6d} | {n_v6:6d} | {n_rej:5d} | {gap:6d}")

    print("-" * 70)
    print(f"{'TOTAL':22s} | {total_target:6d} | {total_meta:6d} | {total_v6:6d} | {total_rej:5d} | {max(0, total_target - total_v6):6d}")

    if args.export_manifest:
        if any_gap:
            print("ERROR: Not all categories reached target quota (Gap > 0); manifest not written.", file=sys.stderr)
            sys.exit(1)
        mpath = out_root / "manifest_verified.jsonl"
        with open(mpath, "w", encoding="utf-8") as f:
            for r in verified_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Exported {len(verified_records)} verified entries -> {mpath}")

    if below_min:
        print(f"ERROR: One or more categories have fewer than --min-per-cat={args.min_per_cat} complete samples.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
