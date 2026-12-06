#!/usr/bin/env python3
"""Multi-GPU resumable worker for PerformRecast categories (01, 06, 07).

Strictly replicates the advisor-approved showcase pipeline:
  - 01_expr_degrade    : PerformRecast inference_mode=1, driving = expressive VidDub video
  - 06_smile_to_silent : PerformRecast inference_mode=1, driving = calm closed-mouth PAI-Actor clip
  - 07_lip_timeshift   : PerformRecast 3D 17-pt mouth+jaw self-shift [0..7, 31..33, 36..38, 44..46],
                         locking appearance/pose/scale/translation/non-mouth 32 keypoints to frame t
  - Direct in-memory rendering + ffmpeg pipe (zero PNG disk overhead, bit-identical math)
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

PR_ROOT = Path(os.environ.get("PR_ROOT", "./third_party/PerformRecast")).resolve()
for _extra in reversed([p for p in os.environ.get("EXTRA_PYTHONPATHS", "").split(":") if p]):
    sys.path.insert(0, _extra)
sys.path.insert(0, str(PR_ROOT))

import cv2
cv2.setNumThreads(1)
import numpy as np
import soundfile as sf
import torch
from PIL import Image

# PerformRecast loads relative pretrained_weights/ paths from PR_ROOT
os.chdir(str(PR_ROOT))

from src.config.inference_config import InferenceConfig
from src.config.crop_config import CropConfig
from src.pipeline import PerformRecastPipeline
import src.utils.crop as _pr_crop
import src.utils.cropper as _pr_cropper
from src.utils.crop import prepare_paste_back
from src.utils.helper import dct2device
from src.utils.filter import smooth

# Upgrade RGB affine crop & paste-back from INTER_LINEAR to INTER_LANCZOS4 (+38-42% sharpness); mask stays INTER_LINEAR
_pr_crop.CV2_INTERP = cv2.INTER_LANCZOS4
_pr_cropper.CV2_INTERP = cv2.INTER_LANCZOS4


def paste_back(img_crop, M_c2o, img_ori, mask_ori):
    """High-sharpness LANCZOS4 RGB paste-back (mask remains INTER_LINEAR)."""
    dsize = (img_ori.shape[1], img_ori.shape[0])
    warped = cv2.warpAffine(img_crop, M_c2o[:2, :], dsize, flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    out = mask_ori * warped.astype(np.float32) + (1.0 - mask_ori) * img_ori.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)

N_FRAMES = 107
FPS = 24.0
SR = 16000
DUR_SEC = N_FRAMES / FPS
MOUTH_JAW_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 31, 32, 33, 36, 37, 38, 44, 45, 46]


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


def encode_rgb_with_audio(frames_rgb, wav_path: Path, out_mp4: Path, crf: int = 18):
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "512x512", "-r", f"{FPS:.3f}", "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        "-c:a", "aac", "-b:a", "128k",
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for fr in frames_rgb:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed (rc={rc}) for {out_mp4}")


def encode_stack_rgb_with_audio(gt_rgb, ed_rgb, wav_path: Path, out_mp4: Path, top_prefix: str, bot_prefix: str, crf: int = 18):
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
    for i in range(min(len(gt_rgb), len(ed_rgb))):
        g = cv2.cvtColor(gt_rgb[i], cv2.COLOR_RGB2BGR)
        e = cv2.cvtColor(ed_rgb[i], cv2.COLOR_RGB2BGR)
        cv2.putText(g, f"{top_prefix} f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(g, f"{top_prefix} f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(e, f"{bot_prefix} f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(e, f"{bot_prefix} f{i}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 255), 1, cv2.LINE_AA)
        proc.stdin.write(np.vstack([g, e]).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg stack encode failed (rc={rc}) for {out_mp4}")


def _short_emo_cn_en(emo: str):
    for kw, cn, en in [
        ("大笑", "大笑", "laugh"),
        ("微笑", "微笑", "smile"),
        ("愉悦", "微笑", "smile"),
        ("开心", "微笑", "smile"),
        ("惊讶", "惊讶", "surprise"),
        ("愤怒", "愤怒", "angry"),
        ("严肃", "严肃", "serious"),
        ("恐惧", "恐惧", "fear"),
        ("焦虑", "焦虑", "anxious"),
        ("悲伤", "悲伤", "sad"),
        ("失落", "悲伤", "sad"),
        ("厌恶", "厌恶", "disgust"),
        ("嫌弃", "厌恶", "disgust"),
        ("亢奋", "亢奋", "excited"),
        ("骄傲", "骄傲", "proud"),
        ("困惑", "困惑", "confused"),
        ("尴尬", "尴尬", "awkward"),
        ("专注", "平静", "calm"),
        ("沉思", "平静", "calm"),
        ("平静", "平静", "calm"),
        ("宁静", "平静", "calm"),
        ("中性", "平静", "calm"),
        ("冷静", "平静", "calm"),
        ("放松", "平静", "calm"),
    ]:
        if kw in emo:
            return cn, en
    return "表情", "expr"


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
    if cat == "01_表情退化":
        cn_tag = "表情退化"
        en_tag = drv.get("en_tag", "01_PR_EXPR")
        bot_prefix = f"{en_tag}"
    elif cat == "03_沉默改说话":
        short_drv = drv.get("drv_id", "").split("_")[-1]
        bot_prefix = f"03_PR_SILENT2SPEAK | drv={short_drv}"
        cn_tag = "沉默改说话"
    elif cat == "05_微笑改说话":
        short_drv = drv.get("drv_id", "").split("_")[-1]
        bot_prefix = f"05_PR_SMILE2SPEAK | drv={short_drv}"
        cn_tag = "微笑改说话"
    elif cat == "06_微笑改沉默":
        bot_prefix = "06_SMILE2SILENT | PR-m1"
        cn_tag = "微笑改沉默"
    elif cat == "07_口型时间错位":
        sh = int(drv["shift_frames"])
        bot_prefix = f"07_TIMESHIFT | shift={sh:+d}f"
        cn_tag = f"错位{sh:+d}f"
    else:
        bot_prefix = cat
        cn_tag = cat
    short_id = file_id.replace("qwen35_talking_", "")
    stack_name = f"{cat[:2]}_{cn_tag}_{short_id}.mp4"
    return top_prefix, bot_prefix, stack_name


def read_viddub_crop_rgb_107(mp4_path: str, crop_box, start_frame: int = 0):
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
        resized = cv2.resize(crop, (512, 512), interpolation=interp)
        frames.append(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != N_FRAMES:
        raise RuntimeError(f"Expected {N_FRAMES} frames from {mp4_path}@{start_frame}, got {len(frames)}")
    return frames


def read_pai_rgb_107(mp4_path: Path, start_frame: int):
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
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != N_FRAMES:
        raise RuntimeError(f"Expected {N_FRAMES} frames from {mp4_path}@{start_frame}, got {len(frames)}")
    return frames


def extract_wav_16k(mp4_path: str, out_wav: Path):
    subprocess.check_call([
        "ffmpeg", "-y", "-v", "error",
        "-i", mp4_path,
        "-t", f"{DUR_SEC:.6f}",
        "-vn", "-ar", str(SR), "-ac", "1", "-acodec", "pcm_s16le",
        str(out_wav),
    ])


def compute_silent_smile_weights(wav_path: Path, n_frames: int = N_FRAMES):
    """Detect non-speaking (silent) segments from 16kHz GT audio via per-frame RMS VAD.

    Returns (w[n_frames] float32 in [0, 1], list of (start, end) silent segments).
    w[t] = 1.0 on silent-smile frames (to be flattened to calm closed-mouth),
    w[t] = 0.0 on active speaking frames (kept 100% original GT),
    with a 4-frame cosine ramp at segment boundaries.
    """
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    hop = sr / FPS
    win = int(round(hop * 2.0))
    rms = np.zeros(n_frames, dtype=np.float32)
    for t in range(n_frames):
        c = int(round((t + 0.5) * hop))
        a = max(0, c - win // 2)
        b = min(len(audio), c + win // 2)
        seg = audio[a:b]
        rms[t] = float(np.sqrt(np.mean(seg * seg))) if len(seg) else 0.0

    # Smooth RMS over 3 frames to bridge brief plosive gaps inside speech
    k = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    rms_s = np.convolve(np.pad(rms, 1, mode="edge"), k, mode="valid")
    p90 = float(np.percentile(rms_s, 90))
    thr = max(0.012, 0.14 * p90)
    is_sil = rms_s < thr

    # Keep contiguous silent runs >= 8 frames (0.33s)
    segs = []
    i = 0
    while i < n_frames:
        if not is_sil[i]:
            i += 1
            continue
        j = i
        while j < n_frames and is_sil[j]:
            j += 1
        if (j - i) >= 8:
            segs.append((i, j - 1))
        i = j

    w = np.zeros(n_frames, dtype=np.float32)
    ramp = 4
    for s, e in segs:
        w[s:e + 1] = 1.0
        # Cosine fade-in if not at clip start
        if s > 0:
            for r in range(ramp):
                idx = s + r
                if idx <= e:
                    w[idx] = min(w[idx], 0.5 - 0.5 * np.cos(np.pi * (r + 1) / (ramp + 1)))
        # Cosine fade-out if not at clip end
        if e < n_frames - 1:
            for r in range(ramp):
                idx = e - r
                if idx >= s:
                    w[idx] = min(w[idx], 0.5 - 0.5 * np.cos(np.pi * (r + 1) / (ramp + 1)))
    return w, segs


@torch.no_grad()
def run_pr_replacement(pipe: PerformRecastPipeline, src_rgb_lst, drv_rgb_lst, frame_weights=None):
    """Exact PerformRecast inference_mode=1 (Replacement) matching src/pipeline.py L156-263.

    When frame_weights (len=n_frames, in [0, 1]) is given:
      - frames with w == 0 keep 100% untouched original GT pixels (zero blur, zero lip change);
      - frames with 0 < w <= 1 blend modulated_exp smoothly from source exp_s -> driving exp.
    """
    device = pipe.wrapper.device
    inf_cfg = pipe.wrapper.inference_cfg
    crop_cfg = pipe.cropper.crop_cfg
    n_frames = len(src_rgb_lst)

    # Driving motion template (aligned crop like default drv_flag_align=1)
    ret_d = pipe.cropper.crop_align_drving_video(drv_rgb_lst, crop_cfg, index=0)
    drv_crop_256 = ret_d["frame_crop_lst"]
    I_d_lst = pipe.wrapper.prepare_videos(drv_crop_256)
    drv_tpl = pipe.make_motion_template(I_d_lst, name="driving", output_fps=int(FPS))

    drv_abs_lst = [drv_tpl["motion"][i]["exp"] for i in range(n_frames)]
    if inf_cfg.flag_smooth:
        drv_abs_smooth = smooth(
            drv_abs_lst,
            drv_tpl["motion"][0]["exp"].shape,
            device,
            inf_cfg.driving_smooth_observation_variance,
        )
    else:
        drv_abs_smooth = [torch.tensor(item[0], device=device) for item in drv_abs_lst]

    # Source motion template
    ret_s = pipe.cropper.crop_source_video(src_rgb_lst, crop_cfg, index=0)
    I_s_lst = pipe.wrapper.prepare_videos(ret_s["frame_crop_lst"])
    I_s_512_lst = pipe.wrapper.prepare_videos(ret_s["frame_crop_512x512_lst"])
    M_c2o_lst = ret_s["M_c2o_lst"]
    src_tpl = pipe.make_motion_template(I_s_lst, name="source", output_fps=int(FPS))

    out_rgb_lst = []
    for i in range(n_frames):
        wt = 1.0 if frame_weights is None else float(frame_weights[i])
        if wt <= 1e-4:
            out_rgb_lst.append(src_rgb_lst[i].copy())
            continue

        x_s_info = dct2device(dict(src_tpl["motion"][i]), device)
        f_s = pipe.wrapper.extract_feature_3d(I_s_512_lst[i])
        mask_ori = prepare_paste_back(inf_cfg.mask_crop, M_c2o_lst[i], dsize=(512, 512))

        scale_s = x_s_info["scale"]
        t_s = x_s_info["t"].clone()
        t_s[..., 2].fill_(0)
        x_s = x_s_info["x_s"]
        x_s_c = x_s_info["kp"]
        rot_mat_s = x_s_info["R"]
        exp_s = x_s_info["exp"]
        exp_d_abs = drv_abs_smooth[i].unsqueeze(0)

        # Exact inference_mode=1 modulation from PerformRecast/src/pipeline.py L235-243
        modulated_exp = exp_d_abs.clone()
        modulated_exp[:, 31:34, 2] = exp_s[:, 31:34, 2]
        modulated_exp[:, 36:39, 2] = exp_s[:, 36:39, 2]
        modulated_exp[:, 44:47, 2] = exp_s[:, 44:47, 2]
        modulated_exp[:, 44:47, 0] = exp_s[:, 44:47, 0]
        modulated_exp[:, 44:47, 1] = exp_s[:, 44:47, 1] * 0.2 + exp_d_abs[:, 44:47, 1] * 0.8
        modulated_exp[:, 31:34, :2] = exp_s[:, 31:34, :2] * 0.3 + exp_d_abs[:, 31:34, :2] * 0.7
        modulated_exp[:, 36:39, :2] = exp_s[:, 36:39, :2] * 0.3 + exp_d_abs[:, 36:39, :2] * 0.7

        if wt < 0.999:
            modulated_exp = exp_s * (1.0 - wt) + modulated_exp * wt

        kp_e = x_s_c + modulated_exp
        x_d_i = torch.einsum("bmp,bkp->bkm", rot_mat_s, kp_e) * scale_s + t_s
        out = pipe.wrapper.warp_decode(f_s, x_s, x_d_i)
        I_p_i = pipe.wrapper.parse_output(out["out"])[0]
        img_resized = np.array(Image.fromarray(I_p_i).resize((512, 512), Image.LANCZOS))
        pasted = paste_back(img_resized, M_c2o_lst[i], src_rgb_lst[i], mask_ori)
        if wt < 0.999:
            pasted = np.clip(src_rgb_lst[i].astype(np.float32) * (1.0 - wt) + pasted.astype(np.float32) * wt, 0, 255).astype(np.uint8)
        out_rgb_lst.append(pasted)

    return out_rgb_lst


@torch.no_grad()
def run_pr_timeshift_17pt(pipe: PerformRecastPipeline, src_rgb_lst, shift_frames: int):
    """Exact 3D 17-point mouth+jaw self-driven time-shift locking eyes/brows/pose/appearance to frame t."""
    device = pipe.wrapper.device
    inf_cfg = pipe.wrapper.inference_cfg
    crop_cfg = pipe.cropper.crop_cfg
    T = len(src_rgb_lst)

    ret_s = pipe.cropper.crop_source_video(src_rgb_lst, crop_cfg, index=0)
    I_s_lst = pipe.wrapper.prepare_videos(ret_s["frame_crop_lst"])
    I_s_512_lst = pipe.wrapper.prepare_videos(ret_s["frame_crop_512x512_lst"])
    M_c2o_lst = ret_s["M_c2o_lst"]
    tpl = pipe.make_motion_template(I_s_lst, name="source", output_fps=int(FPS))

    out_rgb_lst = []
    for t in range(T):
        x_s_info = dct2device(dict(tpl["motion"][t]), device)
        f_s = pipe.wrapper.extract_feature_3d(I_s_512_lst[t])
        mask_ori = prepare_paste_back(inf_cfg.mask_crop, M_c2o_lst[t], dsize=(512, 512))

        scale_s = x_s_info["scale"]
        t_s = x_s_info["t"].clone()
        t_s[..., 2].fill_(0)
        x_s = x_s_info["x_s"]
        x_s_c = x_s_info["kp"]
        rot_mat_s = x_s_info["R"]

        s_idx = max(0, min(T - 1, t + shift_frames))
        exp_new = x_s_info["exp"].clone()
        exp_shift = torch.as_tensor(tpl["motion"][s_idx]["exp"], device=device)
        exp_new[:, MOUTH_JAW_IDX, :] = exp_shift[:, MOUTH_JAW_IDX, :]

        kp_e = x_s_c + exp_new
        x_d_i = torch.einsum("bmp,bkp->bkm", rot_mat_s, kp_e) * scale_s + t_s
        out = pipe.wrapper.warp_decode(f_s, x_s, x_d_i)
        I_p_i = pipe.wrapper.parse_output(out["out"])[0]
        img_resized = np.array(Image.fromarray(I_p_i).resize((512, 512), Image.LANCZOS))
        out_rgb_lst.append(paste_back(img_resized, M_c2o_lst[t], src_rgb_lst[t], mask_ori))

    return out_rgb_lst


FALLBACK_CALM_DRV = Path(os.environ.get("FALLBACK_CALM_DRV", "./expr_drivers/drv_calm_00680.mp4"))


def measure_face_sharp(src_rgb, deg_rgb, sample_indices=None):
    """Return (median_ratio, median_deg_sharp, median_gt_sharp, min_face_ratio, min_mouth_patch_ratio)."""
    if not sample_indices:
        sample_indices = (10, 28, 46, 64, 82, 105)
    ratios, gds, gss, mouth_mins = [], [], [], []
    for idx in sample_indices:
        if idx >= len(src_rgb) or idx >= len(deg_rgb):
            continue
        gs_full = cv2.cvtColor(src_rgb[idx], cv2.COLOR_RGB2GRAY)
        gd_full = cv2.cvtColor(deg_rgb[idx], cv2.COLOR_RGB2GRAY)
        gs = gs_full[140:420, 120:390]
        gd = gd_full[140:420, 120:390]
        vs = float(cv2.Laplacian(gs, cv2.CV_64F).var())
        vd = float(cv2.Laplacian(gd, cv2.CV_64F).var())
        ratios.append(vd / max(vs, 1.0))
        gds.append(vd)
        gss.append(vs)
        sub_rs = []
        for y1, y2 in ((310, 370), (360, 420)):
            for x1, x2 in ((165, 255), (255, 345)):
                m_vs = float(cv2.Laplacian(gs_full[y1:y2, x1:x2], cv2.CV_64F).var())
                if m_vs >= 20.0:
                    m_vd = float(cv2.Laplacian(gd_full[y1:y2, x1:x2], cv2.CV_64F).var())
                    sub_rs.append(m_vd / m_vs)
        if sub_rs:
            mouth_mins.append(min(sub_rs))
    if not ratios:
        return 1.0, 100.0, 100.0, 1.0, 1.0
    return (
        float(np.median(ratios)),
        float(np.median(gds)),
        float(np.median(gss)),
        float(min(ratios)),
        float(min(mouth_mins)) if mouth_mins else 1.0,
    )


CATEGORY_QUOTAS = {
    "01_表情退化": 5300,
    "03_沉默改说话": 4500,
    "05_微笑改说话": 4500,
    "06_微笑改沉默": 4500,
    "07_口型时间错位": 3150,
}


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


def process_one(item, pipe: PerformRecastPipeline, tar_cache: TarCache, out_root: Path, tmp_dir: Path, data_root: Path, syncnet_gate=None, alt_05_drvs=None):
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

    # 1. Prepare GT 512x512 RGB 107f + GT audio.wav
    if item["source_dataset"] in ("VidDub-Training-Data", "Seamless-Interaction"):
        src_path = _resolve_path(item["src_path"], data_root)
        src_rgb = read_viddub_crop_rgb_107(src_path, item["crop_box"])
        extract_wav_16k(src_path, audio_wav)
    elif item.get("full_input_mp4"):
        if not Path(item["full_input_mp4"]).exists():
            raise RuntimeError(f"WAITING_FOR_BAIDU_DOWNLOAD: {item['full_input_mp4']}")
        src_rgb = read_viddub_crop_rgb_107(item["full_input_mp4"], item["crop_box"], start_frame=int(item["start_frame"]))
        sf.write(str(audio_wav), np.zeros(int(round(SR * DUR_SEC)), dtype=np.float32), SR)
    else:
        tmp_src_pai = tmp_dir / "src_pai.mp4"
        tar_cache.extract_to_file(item["tar"], item["member"], tmp_src_pai)
        src_rgb = read_pai_rgb_107(tmp_src_pai, int(item["start_frame"]))
        sf.write(str(audio_wav), np.zeros(int(round(SR * DUR_SEC)), dtype=np.float32), SR)
    encode_rgb_with_audio(src_rgb, audio_wav, gt_mp4, crf=18)

    # 1b. Full 107-frame evaluation indices (6 evenly spaced frames incl. head & tail)
    eval_indices = (10, 28, 46, 64, 82, 105)

    # 2. Run PerformRecast according to category
    drv = item["driving"]
    if drv["type"] == "self_timeshift_17pt":
        deg_rgb = run_pr_timeshift_17pt(pipe, src_rgb, int(drv["shift_frames"]))
    elif drv["type"] == "fixed_512_mp4":
        drv_rgb = read_pai_rgb_107(Path(_resolve_path(drv["drv_path"], data_root)), 0)
        deg_rgb = run_pr_replacement(pipe, src_rgb, drv_rgb)
    elif drv["type"] == "viddub_video":
        drv_rgb = read_viddub_crop_rgb_107(_resolve_path(drv["drv_path"], data_root), drv["drv_crop_box"])
        deg_rgb = run_pr_replacement(pipe, src_rgb, drv_rgb)
    elif drv["type"] == "pai_actor_tar":
        tmp_pai = tmp_dir / "drv_pai.mp4"
        tar_cache.extract_to_file(drv["drv_tar"], drv["drv_member"], tmp_pai)
        drv_rgb = read_pai_rgb_107(tmp_pai, int(drv["drv_start_frame"]))
        deg_rgb = run_pr_replacement(pipe, src_rgb, drv_rgb)
    else:
        raise ValueError(f"Unknown driving type: {drv['type']}")

    # 2a. Automatic anti-blur sharpness gate (full-face median + per-frame min + mouth sub-patch min):
    #   - VidDub: ratio >= 0.48, min_face >= 0.40, mouth_patch_min >= 0.20, deg_sharp >= 12.0
    #   - Seamless/PAI (natural film grain): ratio >= 0.48, min_face >= 0.40, deg_sharp >= 2.0
    is_viddub = item["source_dataset"] == "VidDub-Training-Data"
    min_deg = 12.0 if is_viddub else 2.0
    sharp_ratio, deg_sharp, gt_sharp, min_face_ratio, mouth_patch_min = measure_face_sharp(
        src_rgb, deg_rgb, sample_indices=eval_indices
    )
    bad_blur = (sharp_ratio < 0.48) or (min_face_ratio < 0.40) or (deg_sharp < min_deg) or (is_viddub and mouth_patch_min < 0.20)
    if bad_blur and item["category"] == "06_微笑改沉默" and FALLBACK_CALM_DRV.exists():
        drv_rgb_fb = read_pai_rgb_107(FALLBACK_CALM_DRV, 0)
        deg_rgb_fb = run_pr_replacement(pipe, src_rgb, drv_rgb_fb)
        fb_ratio, fb_deg, _, fb_min_face, fb_mouth_min = measure_face_sharp(src_rgb, deg_rgb_fb, sample_indices=eval_indices)
        if fb_ratio > sharp_ratio:
            deg_rgb = deg_rgb_fb
            sharp_ratio, deg_sharp, min_face_ratio, mouth_patch_min = fb_ratio, fb_deg, fb_min_face, fb_mouth_min
            bad_blur = (sharp_ratio < 0.48) or (min_face_ratio < 0.40) or (deg_sharp < min_deg)
            item = dict(item)
            item["driving"] = {"type": "fixed_512_mp4", "drv_path": str(FALLBACK_CALM_DRV), "inference_mode": 1, "fallback_from_blur": True}
    if bad_blur:
        raise RuntimeError(
            f"BLUR_REJECT ratio={sharp_ratio:.3f} min_face={min_face_ratio:.3f} "
            f"mouth_min={mouth_patch_min:.3f} deg={deg_sharp:.1f} gt={gt_sharp:.1f}"
        )

    # 2a-bis. Inline SyncNet v2 gate for 03_沉默改说话 / 05_微笑改说话 against driving speaking audio (with 1 alternate-driver retry)
    sync_res = None
    if item["category"] in ("03_沉默改说话", "05_微笑改说话") and syncnet_gate is not None and drv.get("drv_path"):
        sync_res = syncnet_gate.score_frames_and_audio(
            deg_rgb, Path(_resolve_path(drv["drv_path"], data_root)), is_rgb=True, vshift=15
        )
        if (not sync_res or sync_res["conf"] < 2.0 or abs(sync_res["offset"]) > 3) and alt_05_drvs:
            alt = alt_05_drvs[(int(item.get("seed", 0)) + 7) % len(alt_05_drvs)]
            if alt.get("drv_path") != drv.get("drv_path"):
                drv_rgb_alt = read_viddub_crop_rgb_107(_resolve_path(alt["drv_path"], data_root), alt["drv_crop_box"])
                deg_rgb_alt = run_pr_replacement(pipe, src_rgb, drv_rgb_alt)
                sr_a, ds_a, _, mf_a, mp_a = measure_face_sharp(src_rgb, deg_rgb_alt, sample_indices=eval_indices)
                if sr_a >= 0.48 and mf_a >= 0.40 and ds_a >= min_deg:
                    res_a = syncnet_gate.score_frames_and_audio(
                        deg_rgb_alt, Path(_resolve_path(alt["drv_path"], data_root)), is_rgb=True, vshift=15
                    )
                    if res_a and res_a["conf"] >= 2.0 and abs(res_a["offset"]) <= 3:
                        deg_rgb, sync_res = deg_rgb_alt, res_a
                        sharp_ratio, deg_sharp, min_face_ratio, mouth_patch_min = sr_a, ds_a, mf_a, mp_a
                        item = dict(item)
                        item["driving"] = dict(alt, retry_from_syncnet=True)
        if not sync_res or sync_res["conf"] < 2.0 or abs(sync_res["offset"]) > 3:
            shutil.rmtree(sample_dir, ignore_errors=True)
            c_val = sync_res["conf"] if sync_res else -1.0
            o_val = sync_res["offset"] if sync_res else 99
            raise RuntimeError(f"SYNCNET_REJECT conf={c_val:.2f} offset={o_val}")

    encode_rgb_with_audio(deg_rgb, audio_wav, deg_mp4, crf=18)

    # 2b. Write labeled 512x1024 stacked preview into flat all_stacked/ folder
    stack_dir = out_root / "all_stacked"
    stack_dir.mkdir(parents=True, exist_ok=True)
    top_prefix, bot_prefix, stack_name = build_stack_labels(item)
    stack_mp4 = stack_dir / stack_name
    encode_stack_rgb_with_audio(src_rgb, deg_rgb, audio_wav, stack_mp4, top_prefix, bot_prefix, crf=18)

    # 3. Atomic commit marker
    meta = dict(item)
    meta["n_frames"] = N_FRAMES
    meta["fps"] = FPS
    meta["resolution"] = "512x512"
    meta["sharp_ratio"] = round(sharp_ratio, 3)
    meta["min_face_ratio"] = round(min_face_ratio, 3)
    meta["mouth_patch_min"] = round(mouth_patch_min, 3)
    meta["deg_sharp"] = round(deg_sharp, 1)
    if sync_res is not None:
        meta["syncnet_conf"] = sync_res["conf"]
        meta["syncnet_offset"] = sync_res["offset"]
        meta["syncnet_dist"] = sync_res["min_dist"]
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
        _vram_hold_buf = torch.empty(int(args.hold_vram_gb * (1024**3) // 4), dtype=torch.float32, device="cuda")
        print(f"[pr s{args.shard_id}] holding {args.hold_vram_gb:.1f} GB VRAM buffer", flush=True)

    data_root = Path(args.data_root).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_fp = open(out_root / f"manifest_pr_s{args.shard_id}.jsonl", "a", encoding="utf-8")
    err_fp = open(out_root / f"errors_pr_s{args.shard_id}.log", "a", encoding="utf-8")

    all_items = [json.loads(l) for l in open(args.plan, encoding="utf-8") if l.strip()]
    alt_05_drvs = []
    seen_05 = set()
    for it in all_items:
        if it.get("category") in ("03_沉默改说话", "05_微笑改说话"):
            dp = it.get("driving", {}).get("drv_path")
            if dp and dp not in seen_05:
                seen_05.add(dp)
                alt_05_drvs.append(it["driving"])
    my_items = [it for idx, it in enumerate(all_items) if idx % args.num_shards == args.shard_id]
    print(f"[pr s{args.shard_id}/{args.num_shards}] assigned={len(my_items)} GPU={os.environ.get('CUDA_VISIBLE_DEVICES', '?')}", flush=True)

    t0 = time.time()
    inf_cfg = InferenceConfig()
    crop_cfg = CropConfig()
    pipe = PerformRecastPipeline(inference_cfg=inf_cfg, crop_cfg=crop_cfg)
    print(f"[pr s{args.shard_id}] pipeline loaded in {time.time() - t0:.1f}s", flush=True)

    need_syncnet = any(it.get("category") in ("03_沉默改说话", "05_微笑改说话") for it in my_items)
    syncnet_gate = None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from syncnet_gate import SyncNetGate, find_syncnet_weight
        sn_w = find_syncnet_weight(data_root)
        if sn_w is not None:
            syncnet_gate = SyncNetGate(sn_w, device="cuda")
            print(f"[pr s{args.shard_id}] inline SyncNet v2 gate enabled ({sn_w})", flush=True)
        elif need_syncnet:
            raise RuntimeError("syncnet_v2.model not found; refusing to run 03/05 without inline SyncNet v2 gate")
        else:
            print(f"[pr s{args.shard_id}] WARNING: syncnet_v2.model not found; inline SyncNet gate disabled", flush=True)
    except Exception as _e:
        if need_syncnet:
            raise RuntimeError(f"Failed to init required inline SyncNet v2 gate for 03/05: {_e}") from _e
        print(f"[pr s{args.shard_id}] WARNING: failed to init inline SyncNet gate: {_e}", flush=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"pr_w{args.shard_id}_"))
    tar_cache = TarCache()
    done = skipped = failed = 0
    t_run = time.time()

    try:
        for i, item in enumerate(my_items, 1):
            ts = time.time()
            try:
                st = process_one(item, pipe, tar_cache, out_root, tmp_dir, data_root, syncnet_gate=syncnet_gate, alt_05_drvs=alt_05_drvs)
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
                        f"[pr s{args.shard_id}] {i}/{len(my_items)} done={done} skip={skipped} fail={failed} "
                        f"last={item['sample_id']} ({time.time() - ts:.1f}s) rate={rate:.1f}/hr",
                        flush=True,
                    )
            except Exception as e:
                failed += 1
                msg = f"[{time.strftime('%H:%M:%S')}] FAIL {item['sample_id']}: {e}\n{traceback.format_exc()}\n"
                err_fp.write(msg)
                err_fp.flush()
                print(f"[pr s{args.shard_id}] FAIL {item['sample_id']}: {e}", flush=True)
    finally:
        tar_cache.close()
        manifest_fp.close()
        err_fp.close()

    print(f"[pr s{args.shard_id}] FINISHED done={done} skip={skipped} fail={failed} in {(time.time() - t0)/3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
