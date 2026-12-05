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
CLOSED_PCT = 20        # reference = mean offset over SMIRK's most-closed X% frames
R_IN, R_OUT = 1.15, 2.1   # weight 1 inside R_IN * lip radius, cosine falloff to 0 at R_OUT * lip radius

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


def transfer(P, V, S):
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
    for k, t in enumerate(people):
        out[t], _ = transfer(P[t], V[t], SV[k])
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
