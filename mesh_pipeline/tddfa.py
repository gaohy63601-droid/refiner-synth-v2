"""Minimal 3DDFA_V2 (MobileNet-1, 120x120, ONNX) inference, numpy only.
Follows cleardusk/3DDFA_V2: roi from face box, BGR crop -> (x-127.5)/128, param = out*std+mean,
62 params = 12 pose (3x4) + 40 shape + 10 expression on BFM (no neck, 38365 vertices)."""
import os

import cv2
import numpy as np
import onnxruntime as ort

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "3ddfa")
_B = np.load(os.path.join(D, "bfm_noneck_v3.npz"))
U = _B["u"].astype(np.float32)               # (3N,1)
W_SHP = _B["w_shp"].astype(np.float32)       # (3N,40)
W_EXP = _B["w_exp"].astype(np.float32)       # (3N,10)
TRI = _B["tri"].T.astype(np.int32)           # (F,3)
KPT = _B["keypoints"].astype(np.int64)       # (204,) indices into flattened 3N
PMEAN, PSTD = _B["param_mean"].astype(np.float32), _B["param_std"].astype(np.float32)
N_V = U.shape[0] // 3
KPT_V = (KPT[0::3] // 3)                     # 68 vertex ids


def session(gpu=None):
    prov = [("CUDAExecutionProvider", {"device_id": int(gpu)}), "CPUExecutionProvider"] if gpu is not None else ["CPUExecutionProvider"]
    return ort.InferenceSession(os.path.join(D, "mb1_120x120.onnx"), providers=prov)


def roi_from_box(box):
    l, t, r, b = box
    old = (r - l + b - t) / 2.0
    cx, cy = r - (r - l) / 2.0, b - (b - t) / 2.0 + old * 0.14
    size = old * 1.58
    return np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2], np.float32)


def predict(sess, frame, roi):
    sx = (roi[2] - roi[0]) / 120.0; sy = (roi[3] - roi[1]) / 120.0
    M = np.array([[1 / sx, 0, -roi[0] / sx], [0, 1 / sy, -roi[1] / sy]], np.float32)
    img = cv2.warpAffine(frame, M, (120, 120), flags=cv2.INTER_LINEAR)
    x = ((img.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
    out = sess.run(None, {"input": x})[0][0]
    return out * PSTD + PMEAN


def split(param):
    P = param[:12].reshape(3, 4)
    return P[:, :3], P[:, 3:], param[12:52].reshape(-1, 1), param[52:62].reshape(-1, 1)


def to_image(pts3d, roi):
    """3DDFA similar_transform: model 120x120 space -> original image (x, y, z)."""
    p = pts3d.copy()
    p[0] -= 1; p[2] -= 1; p[1] = 120 - p[1]
    sx = (roi[2] - roi[0]) / 120.0; sy = (roi[3] - roi[1]) / 120.0
    p[0] = p[0] * sx + roi[0]; p[1] = p[1] * sy + roi[1]
    p[2] *= (sx + sy) / 2
    return p.T                                  # (N,3); z larger = closer to camera in 3DDFA


def dense(param, roi, alpha_exp=None):
    R, off, a_s, a_e = split(param)
    if alpha_exp is not None:
        a_e = alpha_exp.reshape(-1, 1)
    v = (U + W_SHP @ a_s + W_EXP @ a_e).reshape(3, -1, order="F")
    return to_image(R @ v + off, roi)


def sparse68(param, roi):
    R, off, a_s, a_e = split(param)
    v = (U[KPT] + W_SHP[KPT] @ a_s + W_EXP[KPT] @ a_e).reshape(3, -1, order="F")
    return to_image(R @ v + off, roi)


def fit(sess, frame, box, iters=2):
    """Predict, then re-crop from the predicted 68 landmarks (3DDFA 'landmark' mode)."""
    roi = roi_from_box(box)
    param = predict(sess, frame, roi)
    for _ in range(iters - 1):
        l68 = sparse68(param, roi)
        x1, y1 = l68[:, :2].min(0); x2, y2 = l68[:, :2].max(0)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        size = max(x2 - x1, y2 - y1) * 1.5         # 3DDFA_V2 parse_roi_box_from_landmark
        roi = np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2], np.float32)
        param = predict(sess, frame, roi)
    return param, roi
