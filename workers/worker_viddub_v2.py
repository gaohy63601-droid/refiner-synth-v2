#!/usr/bin/env python3
"""Multi-GPU resumable worker for VidDub categories (02, 03, 04, 05).

Strictly replicates the advisor-approved showcase pipeline:
  - VidDub 2-step DMD full-context (mode="windowed", harmonize=True, 24fps, 512x512, 107f)
  - 04_speak_to_silent: composite_mask="box" + zero silence array (triggers nanargmin patch)
  - 02/03/05: composite_mask="contour" + 16kHz mono speech WAV from strict VidDub pool
  - Atomic commit: writes gt.mp4, degraded.mp4, audio.wav, then meta.json last
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

VIDDUB_ROOT = Path(os.environ.get("VIDDUB_ROOT", "./third_party/VidDub")).resolve()
INSIGHTFACE_ROOT = Path(os.environ.get("INSIGHTFACE_ROOT", "./third_party/PerformRecast/pretrained_weights/insightface")).resolve()
for _extra in reversed([p for p in os.environ.get("EXTRA_PYTHONPATHS", "").split(":") if p]):
    sys.path.insert(0, _extra)
sys.path.insert(0, str(VIDDUB_ROOT))
sys.path.insert(0, str(VIDDUB_ROOT / "scripts"))

import cv2
cv2.setNumThreads(1)
import numpy as np
import soundfile as sf

import infer as viddub_infer

_LIP_APP = None


def check_04_closed_mouth(ed_frames):
    """Return (med_gap, p90_gap) over 7 sampled frames using single-threaded InsightFace 106-pt."""
    global _LIP_APP
    if _LIP_APP is None:
        import onnxruntime as ort
        _orig = ort.InferenceSession

        class _ST(_orig):
            def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
                so = sess_options or ort.SessionOptions()
                so.intra_op_num_threads = 2
                so.inter_op_num_threads = 1
                super().__init__(path_or_bytes, sess_options=so, *args, **kwargs)

        ort.InferenceSession = _ST
        from insightface.app import FaceAnalysis
        _LIP_APP = FaceAnalysis(
            name="buffalo_l",
            root=str(INSIGHTFACE_ROOT),
            providers=["CPUExecutionProvider"],
            allowed_modules=["detection", "landmark_2d_106"],
        )
        _LIP_APP.prepare(ctx_id=-1, det_size=(256, 256))
    ratios = []
    for idx in range(len(ed_frames)):
        faces = _LIP_APP.get(ed_frames[idx])
        if faces:
            lm = faces[0].landmark_2d_106
            inner = float(
                np.linalg.norm(lm[60] - lm[62])
                + np.linalg.norm(lm[54] - lm[66])
                + np.linalg.norm(lm[57] - lm[70])
            ) / 3.0
            # Normalize by the person's own outer lip height (upper outer 71 -> lower outer 53)
            outer = float(np.linalg.norm(lm[71] - lm[53])) + 1e-6
            ratios.append(inner / outer)
    if len(ratios) < max(1, len(ed_frames) - 2):
        return 1.0, 1.0, 1.0
    arr = np.asarray(ratios, dtype=np.float32)
    return float(np.median(arr)), float(np.percentile(arr, 98)), float(np.max(arr))

WEIGHT_ROOT = Path(os.environ.get("VIDDUB_WEIGHT_ROOT", str(VIDDUB_ROOT / "weights")))
MODEL_DIR = WEIGHT_ROOT / "VidDub"
N_FRAMES = 107
FPS = 24.0
SR = 16000
DUR_SEC = N_FRAMES / FPS  # 4.458333...s


class TarCache:
    """O(1) random-access tar reader with cached member index."""

    def __init__(self):
        self._handles = {}
        self._indices = {}

    def extract_to_file(self, tar_path: str, member_name: str, dst_path: Path):
        if tar_path not in self._handles:
            tf = tarfile.open(tar_path, "r")
            self._handles[tar_path] = tf
            self._indices[tar_path] = {m.name: m for m in tf.getmembers()}
        tf = self._handles[tar_path]
        ti = self._indices[tar_path][member_name]
        with tf.extractfile(ti) as src, open(dst_path, "wb") as dst:
            dst.write(src.read())

    def close(self):
        for tf in self._handles.values():
            try:
                tf.close()
            except Exception:
                pass


def encode_frames_with_audio(frames_bgr, wav_path: Path, out_mp4: Path, crf: int = 18):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "512x512", "-r", f"{FPS:.3f}", "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-c:a", "aac", "-b:a", "128k",
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames_bgr:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed (rc={rc}) for {out_mp4}")


def encode_stack_with_audio(gt_bgr, ed_bgr, wav_path: Path, out_mp4: Path, top_prefix: str, bot_prefix: str, crf: int = 18):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "512x1024", "-r", f"{FPS:.3f}", "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-c:a", "aac", "-b:a", "128k",
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(min(len(gt_bgr), len(ed_bgr))):
        g = gt_bgr[i].copy()
        e = ed_bgr[i].copy()
        cv2.putText(g, f"{top_prefix} f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(g, f"{top_prefix} f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(e, f"{bot_prefix} f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(e, f"{bot_prefix} f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 255), 1, cv2.LINE_AA)
        proc.stdin.write(np.vstack([g, e]).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg stack encode failed (rc={rc}) for {out_mp4}")


def build_stack_labels(item):
    if item["source_dataset"] in ("VidDub-Training-Data", "Seamless-Interaction"):
        top_prefix = f"GT | {item['src_id']}"
        file_id = item["src_id"]
    else:
        parts = Path(item["member"]).parts
        clip_tag = parts[-2][-22:] if len(parts) >= 2 else item["src_id"]
        face_tag = Path(item["member"]).stem
        top_prefix = f"GT | {item['src_id']} {clip_tag}/{face_tag}"
        file_id = f"{item['src_id']}_{face_tag}"
    cat = item["category"]
    drv = item["driving"]
    if cat == "02_说话改说不同的话":
        bot_prefix = f"02_SPEAK_DIFF | drv={drv['drv_id'][-6:]}"
        cn_tag = "说话改不同"
    elif cat == "03_沉默改说话":
        bot_prefix = f"03_SILENT2SPEAK | drv={drv['drv_id'][-6:]}"
        cn_tag = "沉默改说话"
    elif cat == "04_说话改沉默":
        bot_prefix = "04_SPEAK2SILENT | box+nanargmin"
        cn_tag = "说话改沉默"
    elif cat == "05_微笑改说话":
        bot_prefix = f"05_SMILE2SPEAK | drv={drv['drv_id'][-6:]}"
        cn_tag = "微笑改说话"
    else:
        bot_prefix = cat
        cn_tag = cat
    short_id = file_id.replace("qwen35_talking_", "")
    stack_name = f"{cat[:2]}_{cn_tag}_{short_id}.mp4"
    return top_prefix, bot_prefix, stack_name


def encode_frames_silent_only(frames_bgr, out_mp4: Path, crf: int = 14):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "512x512", "-r", f"{FPS:.3f}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames_bgr:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed (rc={rc}) for {out_mp4}")


def read_viddub_crop_107(mp4_path: str, crop_box, start_frame: int = 0):
    x0, y0, side = [int(v) for v in crop_box]
    cap = cv2.VideoCapture(mp4_path)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(N_FRAMES):
        ok, fr = cap.read()
        if not ok:
            break
        H, W = fr.shape[:2]
        s = min(side, W, H)
        cx = max(0, min(x0, W - s))
        cy = max(0, min(y0, H - s))
        crop = fr[cy:cy + s, cx:cx + s]
        interp = cv2.INTER_AREA if s > 512 else cv2.INTER_LINEAR
        frames.append(cv2.resize(crop, (512, 512), interpolation=interp))
    cap.release()
    if len(frames) != N_FRAMES:
        raise RuntimeError(f"Expected {N_FRAMES} frames from {mp4_path}@{start_frame}, got {len(frames)}")
    return frames


def read_pai_107(mp4_path: Path, start_frame: int):
    cap = cv2.VideoCapture(str(mp4_path))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frames = []
    for _ in range(N_FRAMES):
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[0] != 512 or fr.shape[1] != 512:
            fr = cv2.resize(fr, (512, 512), interpolation=cv2.INTER_AREA)
        frames.append(fr)
    cap.release()
    if len(frames) != N_FRAMES:
        raise RuntimeError(f"Expected {N_FRAMES} frames from {mp4_path}@{start_frame}, got {len(frames)}")
    return frames


def extract_wav_16k(mp4_path: str, out_wav: Path, dur_sec: float = DUR_SEC):
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error",
        "-i", mp4_path,
        "-t", f"{dur_sec:.6f}",
        "-vn", "-ar", str(SR), "-ac", "1", "-acodec", "pcm_s16le",
        str(out_wav),
    ])


def read_bgr_107(mp4_path: Path):
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while len(frames) < N_FRAMES:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[0] != 512 or fr.shape[1] != 512:
            fr = cv2.resize(fr, (512, 512), interpolation=cv2.INTER_AREA)
        frames.append(fr)
    cap.release()
    if len(frames) != N_FRAMES:
        raise RuntimeError(f"VidDub output had {len(frames)} frames != {N_FRAMES}")
    return frames


CATEGORY_QUOTAS = {
    "02_说话改说不同的话": 7358,
    "03_沉默改说话": 4500,
    "04_说话改沉默": 5270,
    "05_微笑改说话": 4500,
}


def precheck_04_gt_has_closed_ref(gt_frames):
    """Fast CPU pre-check: require at least one contiguous 3-frame closed run (inner/outer <= 0.08)
    so we never burn 40s GPU on non-stop speakers with no closed reference frame."""
    global _LIP_APP
    if _LIP_APP is None:
        check_04_closed_mouth(gt_frames[:1])
    ratios = []
    for idx in range(len(gt_frames)):
        faces = _LIP_APP.get(gt_frames[idx])
        if faces:
            lm = faces[0].landmark_2d_106
            inner = float(
                np.linalg.norm(lm[60] - lm[62])
                + np.linalg.norm(lm[54] - lm[66])
                + np.linalg.norm(lm[57] - lm[70])
            ) / 3.0
            outer = float(np.linalg.norm(lm[71] - lm[53])) + 1e-6
            ratios.append(inner / outer)
        else:
            ratios.append(1.0)
    if len(ratios) < 10:
        return False, 1.0
    arr = np.array(ratios, dtype=np.float32)
    roll3 = np.maximum.reduce([arr[:-2], arr[1:-1], arr[2:]])
    min_3f = float(np.min(roll3))
    return (min_3f <= 0.08), min_3f


def _resolve_path(p: str, data_root: Path) -> str:
    if not p:
        return p
    pp = Path(p)
    return str(pp if pp.is_absolute() else (data_root / pp))


def _count_valid_cat(cat_dir: Path) -> int:
    if not cat_dir.exists():
        return 0
    cnt = 0
    for meta in cat_dir.glob("*/meta.json"):
        if not (meta.parent / "mesh_rejected.txt").exists():
            cnt += 1
    return cnt


def process_one(item, runtime, tar_cache: TarCache, silence_wav: Path, out_root: Path, tmp_dir: Path, data_root: Path, syncnet_gate=None, alt_03_drvs=None):
    sample_dir = out_root / item["category"] / item["sample_id"]
    meta_path = sample_dir / "meta.json"
    if meta_path.exists():
        return "skip"
    quota = CATEGORY_QUOTAS.get(item["category"])
    if quota is not None:
        cat_dir = out_root / item["category"]
        if _count_valid_cat(cat_dir) >= quota:
            return "skip"

    sample_dir.mkdir(parents=True, exist_ok=True)
    gt_mp4 = sample_dir / "gt.mp4"
    deg_mp4 = sample_dir / "degraded.mp4"
    audio_wav = sample_dir / "audio.wav"

    tmp_in_mp4 = tmp_dir / "in_512.mp4"
    tmp_ed_mp4 = tmp_dir / "ed_512.mp4"
    tmp_drv_wav = tmp_dir / "drv_16k.wav"
    tmp_pai_mp4 = tmp_dir / "pai_src.mp4"

    # 1. Prepare GT 512x512 107f frames + GT audio.wav
    if item["source_dataset"] in ("VidDub-Training-Data", "Seamless-Interaction"):
        src_path = _resolve_path(item["src_path"], data_root)
        gt_frames = read_viddub_crop_107(src_path, item["crop_box"])
        extract_wav_16k(src_path, audio_wav, dur_sec=DUR_SEC)
    elif item.get("full_input_mp4"):
        if not Path(item["full_input_mp4"]).exists():
            raise RuntimeError(f"WAITING_FOR_BAIDU_DOWNLOAD: {item['full_input_mp4']}")
        gt_frames = read_viddub_crop_107(item["full_input_mp4"], item["crop_box"], start_frame=int(item["start_frame"]))
        sf.write(str(audio_wav), np.zeros(int(round(SR * DUR_SEC)), dtype=np.float32), SR)
    else:
        tar_cache.extract_to_file(item["tar"], item["member"], tmp_pai_mp4)
        gt_frames = read_pai_107(tmp_pai_mp4, item["start_frame"])
        sf.write(str(audio_wav), np.zeros(int(round(SR * DUR_SEC)), dtype=np.float32), SR)

    encode_frames_with_audio(gt_frames, audio_wav, gt_mp4, crf=18)
    encode_frames_silent_only(gt_frames, tmp_in_mp4, crf=14)

    # 1b. For 04_说话改沉默, fast CPU pre-check for a contiguous 3-frame closed-mouth reference frame
    if item["category"] == "04_说话改沉默":
        ok_ref, min_3f = precheck_04_gt_has_closed_ref(gt_frames)
        if not ok_ref:
            shutil.rmtree(sample_dir, ignore_errors=True)
            raise RuntimeError(f"PRECHECK_NO_CLOSED_REF min_3f={min_3f:.3f}")

    # 2. Prepare driving audio for VidDub
    drv = item["driving"]
    if drv["type"] == "silence":
        drv_wav = silence_wav
    else:
        extract_wav_16k(_resolve_path(drv["drv_path"], data_root), tmp_drv_wav, dur_sec=4.60)
        drv_wav = tmp_drv_wav

    # 3. Run VidDub 2-step DMD windowed inference
    viddub_infer.infer_file(
        runtime,
        video=str(tmp_in_mp4),
        audio=str(drv_wav),
        output=str(tmp_ed_mp4),
        seed=int(item["seed"]),
        mode="windowed",
        composite_mask=drv["composite_mask"],
        harmonize=True,
    )

    ed_frames = read_bgr_107(tmp_ed_mp4)
    sync_res = None
    lip_med = lip_p98 = lip_max = None
    if item["category"] == "04_说话改沉默":
        lip_med, lip_p98, lip_max = check_04_closed_mouth(ed_frames)
        # Full 107-frame closed-mouth gate: block any multi-frame opening (p98 > 0.10 or med > 0.07)
        # while tolerating 1-2 frames of tiny landmark jitter up to max <= 0.13.
        if lip_p98 > 0.10 or lip_max > 0.13 or lip_med > 0.07:
            shutil.rmtree(sample_dir, ignore_errors=True)
            raise RuntimeError(f"SILENCE_NOT_CLOSED med={lip_med:.3f} p98={lip_p98:.3f} max={lip_max:.3f}")
    elif item["category"] in ("02_说话改说不同的话", "03_沉默改说话") and syncnet_gate is not None:
        sync_res = syncnet_gate.score_frames_and_audio(ed_frames, drv_wav, is_rgb=False, vshift=15)
        if (not sync_res or sync_res["conf"] < 2.0 or abs(sync_res["offset"]) > 3) and item["category"] == "03_沉默改说话" and alt_03_drvs:
            alt = alt_03_drvs[(int(item.get("seed", 0)) + 13) % len(alt_03_drvs)]
            if alt.get("drv_path") != drv.get("drv_path"):
                extract_wav_16k(_resolve_path(alt["drv_path"], data_root), tmp_drv_wav, dur_sec=4.60)
                viddub_infer.infer_file(
                    runtime,
                    video=str(tmp_in_mp4),
                    audio=str(tmp_drv_wav),
                    output=str(tmp_ed_mp4),
                    seed=int(item["seed"]) + 100000,
                    mode="windowed",
                    composite_mask=alt.get("composite_mask", drv["composite_mask"]),
                    harmonize=True,
                )
                ed_alt = read_bgr_107(tmp_ed_mp4)
                res_a = syncnet_gate.score_frames_and_audio(ed_alt, tmp_drv_wav, is_rgb=False, vshift=15)
                if res_a and res_a["conf"] >= 2.0 and abs(res_a["offset"]) <= 3:
                    ed_frames, sync_res = ed_alt, res_a
                    item = dict(item)
                    item["driving"] = dict(alt, retry_from_syncnet=True)
        if not sync_res or sync_res["conf"] < 2.0 or abs(sync_res["offset"]) > 3:
            shutil.rmtree(sample_dir, ignore_errors=True)
            c_val = sync_res["conf"] if sync_res else -1.0
            o_val = sync_res["offset"] if sync_res else 99
            raise RuntimeError(f"SYNCNET_REJECT conf={c_val:.2f} offset={o_val}")
    encode_frames_with_audio(ed_frames, audio_wav, deg_mp4, crf=18)

    # 3b. Write labeled 512x1024 stacked preview into flat all_stacked/ folder
    stack_dir = out_root / "all_stacked"
    stack_dir.mkdir(parents=True, exist_ok=True)
    top_prefix, bot_prefix, stack_name = build_stack_labels(item)
    stack_mp4 = stack_dir / stack_name
    encode_stack_with_audio(gt_frames, ed_frames, audio_wav, stack_mp4, top_prefix, bot_prefix, crf=18)

    # 4. Atomic commit marker
    meta = dict(item)
    meta["n_frames"] = N_FRAMES
    meta["fps"] = FPS
    meta["resolution"] = "512x512"
    if sync_res is not None:
        meta["syncnet_conf"] = sync_res["conf"]
        meta["syncnet_offset"] = sync_res["offset"]
        meta["syncnet_dist"] = sync_res["min_dist"]
    if lip_med is not None:
        meta["lip_med"] = round(float(lip_med), 4)
        meta["lip_p98"] = round(float(lip_p98), 4)
        meta["lip_max"] = round(float(lip_max), 4)
    meta["gt_mp4"] = str(gt_mp4)
    meta["degraded_mp4"] = str(deg_mp4)
    meta["audio_wav"] = str(audio_wav)
    meta["stacked_mp4"] = str(stack_mp4)
    meta["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp_meta = sample_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_meta.rename(meta_path)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "."))
    ap.add_argument("--out-root", default=os.environ.get("OUT_ROOT", "./refiner_synth_v2_out"))
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--hold-vram-gb", type=float, default=0.0, help="Optional static VRAM buffer in GB")
    args = ap.parse_args()

    _vram_hold_buf = None
    if args.hold_vram_gb > 0:
        import torch
        _vram_hold_buf = torch.empty(int(args.hold_vram_gb * (1024**3) // 4), dtype=torch.float32, device="cuda")
        print(f"[viddub s{args.shard_id}] holding {args.hold_vram_gb:.1f} GB VRAM buffer", flush=True)

    data_root = Path(args.data_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_fp = open(out_root / f"manifest_viddub_s{args.shard_id}.jsonl", "a", encoding="utf-8")
    err_fp = open(out_root / f"errors_viddub_s{args.shard_id}.log", "a", encoding="utf-8")

    all_items = [json.loads(l) for l in open(args.plan, encoding="utf-8") if l.strip()]
    alt_03_drvs = []
    seen_03 = set()
    for it in all_items:
        if it.get("category") == "03_沉默改说话":
            dp = it.get("driving", {}).get("drv_path")
            if dp and dp not in seen_03:
                seen_03.add(dp)
                alt_03_drvs.append(it["driving"])
                if len(alt_03_drvs) >= 200:
                    break
    my_items = [it for idx, it in enumerate(all_items) if idx % args.num_shards == args.shard_id]
    print(f"[viddub s{args.shard_id}/{args.num_shards}] assigned={len(my_items)} GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}", flush=True)

    t0 = time.time()
    # Encode empty prompt once on CPU and cache on disk to avoid 11GB umt5-xxl GPU VRAM spike
    viddub_infer.import_runtime()
    cache_ctx = out_root / "empty_text_context.pt"
    _orig_enc = viddub_infer.full_context_runtime.encode_empty_text_context

    def _cached_empty_ctx(device, torch_dtype=None):
        import torch
        if cache_ctx.exists():
            return torch.load(cache_ctx, map_location="cpu")
        ctx = _orig_enc(device, torch_dtype=torch.bfloat16)
        tmp_c = cache_ctx.with_suffix(f".pt.{os.getpid()}.tmp")
        torch.save(ctx, tmp_c)
        os.replace(tmp_c, cache_ctx)
        return ctx

    viddub_infer.full_context_runtime.encode_empty_text_context = _cached_empty_ctx

    runtime = viddub_infer.load_inference_runtime(
        model=str(MODEL_DIR),
        weight_root=str(WEIGHT_ROOT),
        device="cuda",
    )
    print(f"[viddub s{args.shard_id}] model loaded in {time.time() - t0:.1f}s", flush=True)

    need_syncnet = any(it.get("category") in ("02_说话改说不同的话", "03_沉默改说话") for it in my_items)
    syncnet_gate = None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from syncnet_gate import SyncNetGate, find_syncnet_weight
        sn_w = find_syncnet_weight(data_root)
        if sn_w is not None:
            syncnet_gate = SyncNetGate(sn_w, device="cuda")
            print(f"[viddub s{args.shard_id}] inline SyncNet v2 gate enabled ({sn_w})", flush=True)
        elif need_syncnet:
            raise RuntimeError("syncnet_v2.model not found; refusing to run 02/03 without inline SyncNet v2 gate")
        else:
            print(f"[viddub s{args.shard_id}] WARNING: syncnet_v2.model not found; inline SyncNet gate disabled", flush=True)
    except Exception as _e:
        if need_syncnet:
            raise RuntimeError(f"Failed to init required inline SyncNet v2 gate for 02/03: {_e}") from _e
        print(f"[viddub s{args.shard_id}] WARNING: failed to init inline SyncNet gate: {_e}", flush=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"vd_w{args.shard_id}_"))
    silence_wav = tmp_dir / "silence_4p6s.wav"
    sf.write(str(silence_wav), np.zeros(int(SR * 4.6), dtype=np.float32), SR)

    tar_cache = TarCache()
    done = skipped = failed = 0
    t_run = time.time()

    try:
        for i, item in enumerate(my_items, 1):
            ts = time.time()
            try:
                st = process_one(item, runtime, tar_cache, silence_wav, out_root, tmp_dir, data_root, syncnet_gate=syncnet_gate, alt_03_drvs=alt_03_drvs)
                if st == "skip":
                    skipped += 1
                    continue
                done += 1
                manifest_fp.write(json.dumps({
                    "sample_id": item["sample_id"],
                    "category": item["category"],
                    "dir": str(out_root / item["category"] / item["sample_id"]),
                }, ensure_ascii=False) + "\n")
                manifest_fp.flush()
                if done <= 3 or done % 10 == 0:
                    rate = done / max(1e-3, (time.time() - t_run) / 3600.0)
                    print(
                        f"[viddub s{args.shard_id}] {i}/{len(my_items)} done={done} skip={skipped} fail={failed} "
                        f"last={item['sample_id']} ({time.time() - ts:.1f}s) rate={rate:.1f}/hr",
                        flush=True,
                    )
            except Exception as e:
                failed += 1
                msg = f"[{time.strftime('%H:%M:%S')}] FAIL {item['sample_id']}: {e}\n{traceback.format_exc()}\n"
                err_fp.write(msg)
                err_fp.flush()
                print(f"[viddub s{args.shard_id}] FAIL {item['sample_id']}: {e}", flush=True)
    finally:
        tar_cache.close()
        manifest_fp.close()
        err_fp.close()

    print(f"[viddub s{args.shard_id}] FINISHED done={done} skip={skipped} fail={failed} in {(time.time() - t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
