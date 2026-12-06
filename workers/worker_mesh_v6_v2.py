#!/usr/bin/env python3
"""Incremental persistent mesh_v6 (MediaPipe + DWPose closed-lip protection + extreme-profile gate) worker.

Strictly reuses the exact extract_mesh_v5.py + mouth_transfer.py pipeline on gt.mp4 only:
  1. extract_mesh_v5.process(gt.mp4, ..., out_npz=mesh_v5.npz) (loads DWPose once)
  2. mouth_transfer.transfer() with persistent SMIRK instance -> mesh_v6.npz + mesh_v6.mp4
  3. Atomic rename so partial files are never left behind; sleeps 10s when caught up.
"""
import argparse
import os
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, str(Path(os.environ.get("MESH_ROOT", str(Path(__file__).resolve().parent.parent / "mesh_pipeline"))).resolve()))
import numpy as np
import torch
torch.backends.cudnn.enabled = False
import onnxruntime as ort
import extract_mesh_v5 as v5  # noqa: E402
import mouth_transfer as mt   # noqa: E402

# Prefer CUDAExecutionProvider for DWPose (~4x faster: ~21s vs ~80s/clip) when available;
# fall back cleanly to CPUExecutionProvider if ORT_FORCE_CPU=1 or CUDA provider init fails.
_ORIG_ORT_SESSION = ort.InferenceSession


class _SmartOrtSession(_ORIG_ORT_SESSION):
    def __init__(self, path_or_bytes, sess_options=None, providers=None, **kwargs):
        if sess_options is None:
            sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 4
        sess_options.inter_op_num_threads = 1
        force_cpu = os.environ.get("ORT_FORCE_CPU", "0") == "1"
        has_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        if not force_cpu and has_cuda:
            try:
                use_prov = providers if providers else ["CUDAExecutionProvider", "CPUExecutionProvider"]
                super().__init__(path_or_bytes, sess_options=sess_options, providers=use_prov, **kwargs)
                return
            except Exception:
                pass
        super().__init__(path_or_bytes, sess_options=sess_options, providers=["CPUExecutionProvider"])


ort.InferenceSession = _SmartOrtSession

CAT_DIRS = [
    "01_表情退化",
    "02_说话改说不同的话",
    "03_沉默改说话",
    "04_说话改沉默",
    "05_微笑改说话",
    "06_微笑改沉默",
    "07_口型时间错位",
]
TOTAL_TARGET = 34578


def extract_v6_one(sample_dir: Path, det, pose, sm=None):
    gt_mp4 = sample_dir / "gt.mp4"
    v5_npz = sample_dir / "mesh_v5.npz"
    v6_npz = sample_dir / "mesh_v6.npz"
    v6_mp4 = sample_dir / "mesh_v6.mp4"

    # Step 1: mesh_v5 (skip unused mesh_v5.mp4 encode; ignore legacy caches lacking dw_r/dw_conf)
    need_v5 = not v5_npz.exists()
    if not need_v5:
        try:
            _chk = np.load(str(v5_npz))
            if "dw_r" not in _chk or "dw_conf" not in _chk:
                need_v5 = True
        except Exception:
            need_v5 = True
    if need_v5:
        tmp_v5 = sample_dir / f"mesh_v5.{os.getpid()}.tmp.npz"
        v5.process(str(gt_mp4), None, None, str(tmp_v5), None, 0, det, pose)
        os.replace(tmp_v5, v5_npz)

    # Step 2: Direct mesh_v5 + smooth DWPose closed-lip correction (SMIRK removed: -32% 8-pt contour error, 2x faster)
    frames = v5.read_frames(str(gt_mp4))
    T = len(frames)
    H, W = frames[0].shape[:2]
    m = np.load(str(v5_npz))
    P, V = m["pts"].astype(np.float64), m["valid"]

    people = [t for t in range(len(P)) if V[t].any()]
    # Strict single-face & anti-occlusion gate (verified on occluded 03_pai_07023_a3 which produced 2 overlapping meshes)
    if len(people) != 1:
        raise RuntimeError(f"MESH_REJECT_MULTIFACE people={len(people)} valid_shape={V.shape}")
    valid_ratio = float(V[people[0]].mean())
    if valid_ratio < 0.98:
        raise RuntimeError(f"MESH_REJECT_OCCLUDED valid_ratio={valid_ratio:.3f} < 0.98")
    # Reject sustained extreme side-profile clips (median |yaw| > 40 deg, <1% of dataset)
    p0 = P[people[0]][V[people[0]]]
    yaw_proxy = np.abs((p0[:, 1, 0] - p0[:, 234, 0]) / np.maximum(1.0, p0[:, 454, 0] - p0[:, 234, 0]) - 0.5) * 120.0
    med_yaw = float(np.median(yaw_proxy))
    if med_yaw > 40.0:
        raise RuntimeError(f"MESH_REJECT_EXTREME_PROFILE med_yaw={med_yaw:.1f}")

    out = P.copy()
    dw_r_all = m["dw_r"] if "dw_r" in m else None
    dw_c_all = m["dw_conf"] if "dw_conf" in m else None
    for t in people:
        out[t] = mt.refine_v5_only(
            P[t], V[t],
            dw_r=dw_r_all[t] if dw_r_all is not None else None,
            dw_conf=dw_c_all[t] if dw_c_all is not None else None,
        )

    tmp_v6_mp4 = sample_dir / "mesh_v6.tmp.mp4"
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W}x{H}", "-r", "24", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(tmp_v6_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    blank = np.zeros_like(frames[0])
    for i in range(T):
        faces = [out[t, i, :, :2] for t in range(len(out)) if V[t, i]]
        c = v5.draw_faces(blank.copy(), faces) if faces else blank
        enc.stdin.write(c.tobytes())
    enc.stdin.close()
    rc = enc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mesh_v6 encode failed rc={rc}")

    tmp_v6_npz = sample_dir / "mesh_v6.tmp.npz"
    np.savez(
        str(tmp_v6_npz),
        pts=out.astype(np.float32),
        valid=V,
        fps=24.0,
        frame_size=np.array([W, H]),
        version=np.array("v6_nosmirk_dw2"),
    )
    os.replace(tmp_v6_mp4, v6_mp4)
    os.replace(tmp_v6_npz, v6_npz)


def _is_v6_current(v6_npz: Path) -> bool:
    try:
        z = np.load(str(v6_npz))
        return "version" in z and str(z["version"]) == "v6_nosmirk_dw2"
    except Exception:
        return False


def scan_pending(out_root: Path, shard_id: int, num_shards: int):
    pending = []
    total_done_v6 = 0
    for cat in CAT_DIRS:
        cdir = out_root / cat
        if not cdir.exists():
            continue
        with os.scandir(cdir) as it:
            for entry in it:
                if not entry.is_dir():
                    continue
                p = Path(entry.path)
                if (p / "mesh_v6.npz").exists() and (p / "mesh_v6.mp4").exists() and _is_v6_current(p / "mesh_v6.npz"):
                    total_done_v6 += 1
                    continue
                if (p / "mesh_rejected.txt").exists():
                    continue
                if not (p / "meta.json").exists():
                    continue
                if (zlib.crc32(entry.name.encode("utf-8")) % num_shards) == shard_id:
                    pending.append(p)
    pending.sort()
    return pending, total_done_v6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.environ.get("OUT_ROOT", "./refiner_synth_v2_out"))
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--once", action="store_true", help="Exit after draining currently pending samples (for smoke tests)")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    err_fp = open(out_root / f"errors_mesh_s{args.shard_id}.log", "a", encoding="utf-8")

    print(
        f"[mesh_v6 s{args.shard_id}/{args.num_shards}] loading DWPose + MediaPipe (SMIRK removed) on GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}...",
        flush=True,
    )
    t0 = time.time()
    det, pose = v5.make_dwpose(0)
    sm = None
    print(f"[mesh_v6 s{args.shard_id}] models loaded in {time.time() - t0:.1f}s", flush=True)

    done = failed = 0
    t_run = time.time()
    try:
        while True:
            pending, total_done_v6 = scan_pending(out_root, args.shard_id, args.num_shards)
            if not pending:
                if args.once or total_done_v6 >= TOTAL_TARGET:
                    print(f"[mesh_v6 s{args.shard_id}] DONE ({total_done_v6}/{TOTAL_TARGET})", flush=True)
                    break
                time.sleep(10)
                continue
            for sample_dir in pending:
                ts = time.time()
                try:
                    extract_v6_one(sample_dir, det, pose, sm)
                    done += 1
                    if done <= 3 or done % 20 == 0:
                        rate = done / max(1e-3, (time.time() - t_run) / 3600.0)
                        print(
                            f"[mesh_v6 s{args.shard_id}] done={done} fail={failed} "
                            f"last={sample_dir.name} ({time.time() - ts:.1f}s) rate={rate:.1f}/hr",
                            flush=True,
                        )
                except Exception as e:
                    failed += 1
                    err_str = str(e)
                    err_fp.write(f"[{time.strftime('%H:%M:%S')}] FAIL {sample_dir}: {err_str}\n{traceback.format_exc()}\n")
                    err_fp.flush()
                    if "MESH_REJECT_" in err_str:
                        (sample_dir / "mesh_rejected.txt").write_text(err_str + "\n", encoding="utf-8")
                        mp = sample_dir / "meta.json"
                        if mp.exists():
                            try:
                                import json as _json
                                stk = Path(_json.loads(mp.read_text(encoding="utf-8")).get("stacked_mp4", ""))
                                if stk.exists():
                                    stk.unlink(missing_ok=True)
                            except Exception:
                                pass
                    print(f"[mesh_v6 s{args.shard_id}] FAIL {sample_dir.name}: {err_str}", flush=True)
    finally:
        err_fp.close()


if __name__ == "__main__":
    main()
