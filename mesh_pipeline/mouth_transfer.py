#!/usr/bin/env python3
"""mesh_v6 = mesh_v5 everywhere + mouth deformation transferred from SMIRK.
SMIRK (FLAME) -> MediaPipe 478 via the FLAME->MP correspondence (weights/flame2mp478.npz), aligned to the
mesh_v5 face on stable upper-face vertices, mouth offset expressed in the mesh_v5 head frame, the static
model/identity difference removed (reference = SMIRK's most-closed-mouth frames), temporally smoothed,
then added to mesh_v5 with a mouth-region weight. Drawing identical to mesh_v5.
usage: mouth_transfer.py CLIP_DIR"""
import os
import subprocess
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import extract_mesh_v5 as v5  # noqa: E402
import hybrid  # noqa: E402

SIGMA_T = 1.2          # temporal smoothing (frames) of the transferred mouth offset
SIGMA_CORR = 1.0       # temporal smoothing (frames) of 2-layer lip-closure correction (prevents jitter)
CLOSED_PCT = 20        # reference = mean offset over SMIRK's most-closed X% frames
R_IN, R_OUT = 1.15, 2.1   # weight 1 inside R_IN * lip radius, cosine falloff to 0 at R_OUT * lip radius

UPPER_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
LOWER_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
MP_INNER = sorted(set(UPPER_INNER + LOWER_INNER))

can = hybrid._canonical_mp()                                     # (468,3) y up
LIPS = sorted({i for e in v5.mp_fm.FACEMESH_LIPS for i in e})
mc = can[LIPS].mean(0); fwid = np.ptp(can[:, 0])
d = np.linalg.norm((can - mc) * np.array([1.0, 1.0, 0.5]), axis=1)
r_lip = np.linalg.norm((can[LIPS] - mc) * np.array([1.0, 1.0, 0.5]), axis=1).max()
WEIGHT = np.clip((R_OUT * r_lip - d) / ((R_OUT - R_IN) * r_lip), 0, 1)
WEIGHT = 0.5 - 0.5 * np.cos(np.pi * WEIGHT)
WEIGHT = np.concatenate([WEIGHT, np.zeros(10)])                 # irises untouched
ANCHOR = np.where((WEIGHT[:468] == 0) & (can[:, 1] > can[1, 1]))[0]   # zero-weight vertices above the nose tip
can_img = can * np.array([1, -1, -1])                            # image convention (y down, z away)
mp_map = np.load(os.path.join(_HERE, "weights", "flame2mp478.npz")); TRI, BARY = mp_map["tri"], mp_map["bary"]


def to_mp(Vt):
    Q = (Vt[TRI] * BARY[:, :, None]).sum(1)
    iris = [Q[hybrid.R_EYE_RING].mean(0)] * 5 + [Q[hybrid.L_EYE_RING].mean(0)] * 5
    return np.concatenate([Q, np.array(iris)], 0)


def _apply_dwpose_closed_fix(P, idx, dw_r, dw_conf):
    """Smooth DWPose-assisted inner-lip closure on mesh_v5 (no SMIRK):
    Fixes MediaPipe false-open on heavy beards/occlusion when high-conf DWPose + 5-frame neighbors
    agree tightly closed, with zero-phase Gaussian smoothing (SIGMA_CORR) to prevent any jitter."""
    out = P.copy()
    if dw_r is None or dw_conf is None:
        return out
    T = len(P)
    corr = np.zeros((T, 478, 2), dtype=np.float64)
    for i in idx:
        r_dw = float(dw_r[i])
        cf = float(dw_conf[i])
        if not np.isfinite(r_dw):
            continue
        w_mp = float(np.linalg.norm(P[i, 61, :2] - P[i, 291, :2])) + 1e-6
        r_mp = float(np.linalg.norm(P[i, 13, :2] - P[i, 14, :2])) / w_mp
        if r_mp >= 0.045 and r_dw < 0.025 and cf >= 0.55:
            lo, hi = max(0, i - 2), min(T, i + 3)
            nb = dw_r[lo:hi]
            nb = nb[np.isfinite(nb)]
            if len(nb) > 0 and float(np.median(nb)) < 0.030:
                cur_gap = float(np.linalg.norm(out[i, 13, :2] - out[i, 14, :2])) + 1e-6
                tgt_gap = r_dw * w_mp
                scale = min(1.0, tgt_gap / cur_gap)
                for u_idx, l_idx in zip(UPPER_INNER[1:-1], LOWER_INNER[1:-1]):
                    m_y = 0.5 * (out[i, u_idx, 1] + out[i, l_idx, 1])
                    corr[i, u_idx, 1] = (m_y + (out[i, u_idx, 1] - m_y) * scale) - out[i, u_idx, 1]
                    corr[i, l_idx, 1] = (m_y + (out[i, l_idx, 1] - m_y) * scale) - out[i, l_idx, 1]

    starts = [0] + [k for k in range(1, len(idx)) if idx[k] != idx[k - 1] + 1] + [len(idx)]
    for a, b in zip(starts[:-1], starts[1:]):
        seg = idx[a:b]
        if len(seg) >= 3:
            corr[seg] = gaussian_filter1d(corr[seg], SIGMA_CORR, axis=0, mode="nearest")
    out[idx, :, :2] = out[idx, :, :2] + corr[idx]
    return out


def refine_v5_only(P, V, dw_r=None, dw_conf=None):
    """Direct mesh_v5 + smooth DWPose closed-lip correction (SMIRK disabled)."""
    idx = np.where(V)[0]
    if len(idx) < 3:
        return P.copy()
    return _apply_dwpose_closed_fix(P, idx, dw_r, dw_conf)


def _apply_2layer_lip_protection(P, out, idx, dw_r, dw_conf):
    """Smooth 2-layer inner-lip protection using DWPose cross-validation (zero frame-to-frame jitter):
    - Layer 1: When both MediaPipe (P) and DWPose agree closed, prevent SMIRK from prying inner lips open.
    - Layer 2: When MediaPipe falsely opens (e.g. heavy beard), high-confidence DWPose + temporal neighbors
               agree tightly closed -> smoothly close inner lips toward DWPose gap.
    Corrections are temporally smoothed (zero-phase Gaussian, SIGMA_CORR) over contiguous valid runs."""
    if dw_r is None or dw_conf is None:
        return out
    T = len(P)
    corr = np.zeros((T, 478, 2), dtype=np.float64)
    for i in idx:
        r_dw = float(dw_r[i])
        cf = float(dw_conf[i])
        if not np.isfinite(r_dw):
            continue
        w_mp = float(np.linalg.norm(P[i, 61, :2] - P[i, 291, :2])) + 1e-6
        r_mp = float(np.linalg.norm(P[i, 13, :2] - P[i, 14, :2])) / w_mp
        w_v6 = float(np.linalg.norm(out[i, 61, :2] - out[i, 291, :2])) + 1e-6
        r_v6 = float(np.linalg.norm(out[i, 13, :2] - out[i, 14, :2])) / w_v6

        # Layer 1: Both MP and DWPose agree closed, but SMIRK pried mouth open -> restore MP inner lips
        if r_mp < 0.030 and r_dw < 0.035 and cf >= 0.45 and r_v6 > r_mp + 0.010:
            corr[i, MP_INNER, :2] = P[i, MP_INNER, :2] - out[i, MP_INNER, :2]
        # Layer 2: MP falsely open, high-conf DWPose + 5-frame temporal median say tightly closed
        elif r_mp >= 0.045 and r_dw < 0.025 and cf >= 0.55:
            lo, hi = max(0, i - 2), min(T, i + 3)
            nb = dw_r[lo:hi]
            nb = nb[np.isfinite(nb)]
            if len(nb) > 0 and float(np.median(nb)) < 0.030:
                cur_gap = float(np.linalg.norm(out[i, 13, :2] - out[i, 14, :2])) + 1e-6
                tgt_gap = r_dw * w_v6
                scale = min(1.0, tgt_gap / cur_gap)
                for u_idx, l_idx in zip(UPPER_INNER[1:-1], LOWER_INNER[1:-1]):
                    m_y = 0.5 * (out[i, u_idx, 1] + out[i, l_idx, 1])
                    corr[i, u_idx, 1] = (m_y + (out[i, u_idx, 1] - m_y) * scale) - out[i, u_idx, 1]
                    corr[i, l_idx, 1] = (m_y + (out[i, l_idx, 1] - m_y) * scale) - out[i, l_idx, 1]

    # Zero-phase Gaussian smoothing of correction delta over contiguous valid runs prevents any frame-to-frame pop
    starts = [0] + [k for k in range(1, len(idx)) if idx[k] != idx[k - 1] + 1] + [len(idx)]
    for a, b in zip(starts[:-1], starts[1:]):
        seg = idx[a:b]
        if len(seg) >= 3:
            corr[seg] = gaussian_filter1d(corr[seg], SIGMA_CORR, axis=0, mode="nearest")
    out[idx, :, :2] = out[idx, :, :2] + corr[idx]
    return out


def transfer(P, V, S, dw_r=None, dw_conf=None):
    """P (T,478,3) mesh_v5 of one person, V (T,) valid, S (T,5023,3) SMIRK image-space vertices."""
    T = len(V); out = P.copy(); idx = np.where(V)[0]
    if len(idx) < 3:
        return out, None
    loc = np.zeros((T, 478, 3)); frames_R = {}
    open_s = np.full(T, np.nan, dtype=np.float64)
    for i in idx:
        Q = to_mp(S[i])
        open_s[i] = np.linalg.norm(Q[14] - Q[13]) / max(np.ptp(Q[:, 0]), 1.0)
        s, R, t = hybrid._umeyama3(Q[ANCHOR], P[i, ANCHOR])          # SMIRK face onto mesh_v5 (stable vertices)
        Qa = (s * (R @ Q.T)).T + t
        sh, Rh, _ = hybrid._umeyama3(can_img, P[i, :468])             # mesh_v5 head frame
        loc[i] = (Rh.T @ (Qa - P[i]).T).T / sh
        frames_R[i] = (sh, Rh)
    thr = np.nanpercentile(open_s[idx], CLOSED_PCT)
    ref = loc[[i for i in idx if open_s[i] <= thr]].mean(0)
    rel = loc - ref
    # zero-phase smoothing over contiguous valid runs
    starts = [0] + [k for k in range(1, len(idx)) if idx[k] != idx[k - 1] + 1] + [len(idx)]
    for a, b in zip(starts[:-1], starts[1:]):
        seg = idx[a:b]
        if len(seg) >= 3:
            rel[seg] = gaussian_filter1d(rel[seg], SIGMA_T, axis=0, mode="nearest")
    for i in idx:
        sh, Rh = frames_R[i]
        out[i] = P[i] + WEIGHT[:, None] * (sh * (Rh @ rel[i].T).T)
    out = _apply_2layer_lip_protection(P, out, idx, dw_r, dw_conf)
    return out, open_s


_SM = None


def _smirk():
    global _SM
    if _SM is None:
        from smirk_infer import Smirk
        _SM = Smirk("cuda")
    return _SM


def main(D):
    frames = v5.read_frames(f"{D}/video.mp4"); T = len(frames); H, W = frames[0].shape[:2]
    m = np.load(f"{D}/mesh_v5.npz"); P, V = m["pts"].astype(np.float64), m["valid"]
    sm_path = f"{D}/smirk.npz"
    if os.path.exists(sm_path):
        s = np.load(sm_path); SV, people = s["verts"], list(s["people"])
    else:
        sm = _smirk(); people = [t for t in range(len(P)) if V[t].any()]; VV = []
        for t in people:
            idx = np.where(V[t])[0]; L = P[t, :, :, :2].copy()
            for j in range(T):
                if not V[t, j]:
                    L[j] = P[t, idx[np.argmin(np.abs(idx - j))], :, :2]
            VV.append(sm.run(frames, L)["verts"])
        SV = np.stack(VV) if VV else np.zeros((0, T, 5023, 3), dtype=np.float32)
    out = P.copy()
    dw_r_all = m["dw_r"] if "dw_r" in m else None
    dw_c_all = m["dw_conf"] if "dw_conf" in m else None
    for k, t in enumerate(people):
        out[t], _ = transfer(
            P[t], V[t], SV[k],
            dw_r=dw_r_all[t] if dw_r_all is not None else None,
            dw_conf=dw_c_all[t] if dw_c_all is not None else None,
        )
    np.savez(f"{D}/mesh_v6.npz", pts=out.astype(np.float32), valid=V, fps=24.0, frame_size=np.array([W, H]))
    # Write only mesh_v6.mp4 (skip unused 2x-height video_mesh_v6_stack.mp4 & smirk.npz zlib overhead)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                            "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", f"{D}/mesh_v6.mp4"], stdin=subprocess.PIPE)
    blank = np.zeros_like(frames[0])
    for i in range(T):
        faces = [out[t, i, :, :2] for t in range(len(out)) if V[t, i]]
        c = v5.draw_faces(blank.copy(), faces) if faces else blank
        enc.stdin.write(c.tobytes())
    enc.stdin.close(); enc.wait()
    print("done", D)


if __name__ == "__main__":
    main(sys.argv[1])
