"""Convert 3DDFA_V2 (BFM) faces into the MediaPipe 478-point topology and merge them with
MediaPipe tracks where MediaPipe fails (extreme profiles).

1. Fixed vertex map MP468 -> BFM vertex, built once by aligning the MediaPipe canonical face
   model to the BFM mean shape with the 68 shared landmarks (3D similarity) + nearest vertex.
   Iris points 468..477 come from the eye-ring centre.
2. Per track, identity correction: average residual (MediaPipe mesh - converted 3DDFA mesh)
   in the 3DDFA head frame, estimated on frames where both are valid, added back on frames
   where only 3DDFA exists, so the face shape stays the person's MediaPipe shape.
3. Expression: 3DDFA's 10 expression coefficients re-fitted to DWPose's confident mouth/eye
   points (ridge least squares, closed form).
4. Cross-fade over BLEND frames at every MediaPipe <-> 3DDFA switch; the caller then runs the
   usual temporal smoothing over the merged track.
"""
import os

import numpy as np

import tddfa

HERE = os.path.dirname(os.path.abspath(__file__))
BLEND = 6
MP68 = None   # set by caller (extract_mesh_v5.MP68) to avoid a circular import
R_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
L_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]


def _canonical_mp():
    v = [list(map(float, l.split()[1:4])) for l in open(os.path.join(HERE, "weights", "canonical_face_model.obj"))
         if l.startswith("v ")]
    return np.array(v, np.float32)          # (468,3), y up, z towards viewer


def _umeyama3(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(U @ Vt)); D = np.diag([1, 1, d])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / ((a ** 2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s


_MAP = None


def vertex_map(mp68):
    """MP468 -> BFM vertex ids (cached to weights/mp2bfm.npy)."""
    global _MAP
    if _MAP is not None:
        return _MAP
    path = os.path.join(HERE, "weights", "mp2bfm.npy")
    if os.path.exists(path):
        _MAP = np.load(path); return _MAP
    mp = _canonical_mp()
    bfm = tddfa.U.reshape(3, -1, order="F").T                     # (N,3) BFM mean shape
    src = mp[mp68]; dst = bfm[tddfa.KPT_V]
    s, R, t = _umeyama3(src, dst)
    mp_al = (s * (R @ mp.T)).T + t
    ids = np.empty(468, np.int64)
    for k in range(0, 468, 64):                                     # chunked nearest neighbour
        d2 = ((mp_al[k:k + 64, None, :] - bfm[None]) ** 2).sum(-1)
        ids[k:k + 64] = d2.argmin(1)
    np.save(path, ids)
    _MAP = ids
    return ids


def bfm_to_mp(V, ids):
    """Dense BFM vertices in image space (N,3; 3DDFA z: larger = closer) -> (478,3) in
    MediaPipe convention (z smaller = closer, centred)."""
    P = V[ids].copy()
    P[:, 2] = -(P[:, 2] - P[:, 2].mean())
    iris = [P[R_EYE_RING].mean(0)] * 5 + [P[L_EYE_RING].mean(0)] * 5
    return np.concatenate([P, np.array(iris, np.float32)], 0)


def fit_expression(param, roi, kp68, sc68, thr=0.5, lam=2.0):
    """Re-fit the 10 expression coefficients to confident DWPose mouth/eye points."""
    R, off, a_s, a_e = tddfa.split(param)
    sel = [k for k in list(range(36, 48)) + list(range(48, 68)) if sc68[k] > thr]
    if len(sel) < 6:
        return a_e.ravel()
    sx = (roi[2] - roi[0]) / 120.0; sy = (roi[3] - roi[1]) / 120.0
    kid = tddfa.KPT.reshape(-1, 3)[sel]                              # rows of x,y,z in flattened 3N
    base = (tddfa.U[kid.ravel()] + tddfa.W_SHP[kid.ravel()] @ a_s).reshape(-1, 3)   # (n,3)
    E = tddfa.W_EXP[kid.ravel()].reshape(-1, 3, 10)                                 # (n,3,10)
    # image x = sx*((R@v+off)_x - 1) + roi0 ; image y = sy*(120 - (R@v+off)_y) + roi1
    A, b = [], []
    for j, k in enumerate(sel):
        RE = R @ E[j]                                                # (3,10)
        rb = R @ base[j] + off.ravel()
        A.append(sx * RE[0]); b.append(kp68[k, 0] - roi[0] - sx * (rb[0] - 1))
        A.append(-sy * RE[1]); b.append(kp68[k, 1] - roi[1] - sy * (120 - rb[1]))
    A = np.array(A); b = np.array(b)
    reg = lam * np.diag(1.0 / np.maximum(tddfa.PSTD[52:62], 1e-6) ** 2) * (sx ** 2)
    x = np.linalg.solve(A.T @ A + reg, A.T @ b + reg @ a_e.ravel())
    return x


def head_frame(param):
    R = tddfa.split(param)[0]
    s = np.linalg.norm(R[0])
    Rn = R / s
    Rn[1] *= -1                                    # image y points down
    return Rn


def merge_track(mp_pts, mp_valid, dd_pts, dd_valid, dd_R):
    """mp_pts/dd_pts: (T,478,3); valid masks (T,); dd_R: (T,3,3) head rotation of 3DDFA.
    Returns merged pts, merged valid, source array (0 none, 1 mediapipe, 2 3ddfa, 3 blend)."""
    T = len(mp_valid)
    both = np.where(mp_valid & dd_valid)[0]
    corr = np.zeros((478, 3), np.float32)
    if len(both):
        res = []
        for i in both:
            s = np.linalg.norm(dd_pts[i, :, :2].std(0)) / max(np.linalg.norm(mp_pts[i, :, :2].std(0)), 1e-6)
            d = mp_pts[i] - dd_pts[i]
            res.append((dd_R[i].T @ d.T).T)        # into head frame
        corr = np.median(np.stack(res), 0)
    dd_c = dd_pts.copy()
    for i in np.where(dd_valid)[0]:
        dd_c[i] = dd_pts[i] + (dd_R[i] @ corr.T).T
    out = np.zeros_like(mp_pts); src = np.zeros(T, np.int8)
    out[mp_valid] = mp_pts[mp_valid]; src[mp_valid] = 1
    only_dd = dd_valid & ~mp_valid
    out[only_dd] = dd_c[only_dd]; src[only_dd] = 2
    # cross-fade on MediaPipe frames next to a 3DDFA-only stretch
    for i in range(T):
        if src[i] != 1 or not dd_valid[i]:
            continue
        dist = min([abs(i - j) for j in range(max(0, i - BLEND), min(T, i + BLEND + 1)) if src[j] == 2] or [None]) \
            if any(src[max(0, i - BLEND):min(T, i + BLEND + 1)] == 2) else None
        if dist is not None:
            w = 1.0 - dist / (BLEND + 1.0)          # weight of 3DDFA: high next to the switch
            out[i] = (1 - w) * mp_pts[i] + w * dd_c[i]; src[i] = 3
    return out, src > 0, src, corr
