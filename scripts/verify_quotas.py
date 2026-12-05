#!/usr/bin/env python3
"""Verify net valid clip counts (meta.json + mesh_v6.npz, excluding mesh_rejected.txt)
against the locked 34,578 quotas and export unified manifest.jsonl."""
import argparse
import json
import os
from pathlib import Path

QUOTAS = {
    "01_表情退化": 5300,
    "02_说话改说不同的话": 7358,
    "03_沉默改说话": 4500,
    "04_说话改沉默": 5270,
    "05_微笑改说话": 4500,
    "06_微笑改沉默": 4500,
    "07_口型时间错位": 3150,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.environ.get("OUT_ROOT", "./refiner_synth_v2_out"))
    ap.add_argument("--export-manifest", action="store_true", help="Write verified manifest.jsonl to out-root")
    args = ap.parse_args()

    out_root = Path(args.out_root).resolve()
    total_meta = total_v6 = total_rej = total_target = 0
    verified_records = []

    print(f"{'Category':22s} | {'Target':>6s} | {'Meta':>6s} | {'MeshV6':>6s} | {'Rej':>5s} | {'Gap':>6s}")
    print("-" * 70)
    for cat, target in QUOTAS.items():
        cdir = out_root / cat
        n_meta = n_v6 = n_rej = 0
        if cdir.exists():
            for d in sorted(cdir.iterdir()):
                if not d.is_dir():
                    continue
                if (d / "mesh_rejected.txt").exists():
                    n_rej += 1
                    continue
                if (d / "meta.json").exists():
                    n_meta += 1
                    if (d / "mesh_v6.npz").exists() and (d / "mesh_v6.mp4").exists():
                        n_v6 += 1
                        if args.export_manifest:
                            stk = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("stacked_mp4", "")
                            verified_records.append({
                                "sample_id": d.name,
                                "category": cat,
                                "dir": str(d),
                                "gt_mp4": str(d / "gt.mp4"),
                                "degraded_mp4": str(d / "degraded.mp4"),
                                "audio_wav": str(d / "audio.wav"),
                                "mesh_v6_npz": str(d / "mesh_v6.npz"),
                                "mesh_v6_mp4": str(d / "mesh_v6.mp4"),
                                "stacked_mp4": stk,
                            })
        gap = max(0, target - n_v6)
        total_meta += n_meta
        total_v6 += n_v6
        total_rej += n_rej
        total_target += target
        print(f"{cat:22s} | {target:6d} | {n_meta:6d} | {n_v6:6d} | {n_rej:5d} | {gap:6d}")

    print("-" * 70)
    print(f"{'TOTAL':22s} | {total_target:6d} | {total_meta:6d} | {total_v6:6d} | {total_rej:5d} | {max(0, total_target - total_v6):6d}")

    if args.export_manifest:
        mpath = out_root / "manifest_verified.jsonl"
        with open(mpath, "w", encoding="utf-8") as f:
            for r in verified_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Exported {len(verified_records)} verified entries -> {mpath}")


if __name__ == "__main__":
    main()
