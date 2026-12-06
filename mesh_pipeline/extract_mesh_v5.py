#!/usr/bin/env python3
"""Mesh extraction v5 for PAI-Actor control videos.

Fixes over render_v3_fast.py (v4):
  * DWPose runs on EVERY frame (v4 reused boxes for 3 frames -> stale crops, offset mesh).
  * Faces are tracked per person and the crop box is temporally smoothed.
  * Square crop centred on the head, resized to CROP_RES before FaceLandmarker
    (v4 fed tiny, tall, unscaled crops -> shrunken / misplaced meshes).
  * MediaPipe FaceLandmarker in VIDEO mode, one instance per person track
    (v4 used static_image_mode -> every frame fitted independently -> jitter).
  * Per-frame fit check against DWPose's 68 face points (v4 accepted meshes 45% of
    the face size).
  * Zero-phase temporal smoothing: head similarity transform smoothed strongly,
    expression residual lightly, short gaps interpolated, short flickers removed.
  * Drawing is the exact v4 style (same colours / widths / SSAA / iris dots), drawn on
    the same step-2 base (composite_v3_face.mp4), so the trained model's input
    distribution is unchanged.

Outputs per clip: control video (mp4), landmarks (npz), optional overlay preview (mp4).
"""
import argparse
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
DW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dwpose")
sys.path.insert(0, DW_DIR)
import onnxdet   # noqa: E402
import onnxpose  # noqa: E402

W_DIR = os.path.join(HERE, "weights")
YOLOX = os.path.join(W_DIR, "yolox_l.onnx")
DWPOSE = os.path.join(W_DIR, "dw-ll_ucoco_384.onnx")
FL_TASK = os.path.join(W_DIR, "face_landmarker.task")

FPS = 24.0
CROP_RES = 384           # FaceLandmarker input crop size (square)
CROP_SCALE = 2.0         # crop side = CROP_SCALE * max(face w, h) of DWPose 68-pt box
CROP_UP = 0.12           # shift crop centre up by this * face h (68-pt box is brows->chin)
KP_THR = 0.3
FIT_ERR_MAX = 0.10       # max mean |MP68 - DWPose68| / face width to accept a mesh frame
GAP_FILL = 4             # interpolate mesh gaps up to this many frames
MIN_RUN = 6              # drop mesh runs shorter than this (flicker)
SIG_RIGID = 1.5          # temporal sigma (frames) for head similarity transform
SIG_LOCAL = 0.6          # temporal sigma (frames) for expression residual
FRONTAL_GATE = os.environ.get("FRONTAL_GATE", "0") == "1"   # v4 skipped profiles; v5 meshes them too
HYBRID = os.environ.get("HYBRID", "1") == "1"   # 3DDFA_V2 branch where MediaPipe fails (extreme profiles)
DD_ERR_MAX = 0.20        # 3DDFA 68-pt vs DWPose visible points (DWPose guesses occluded side on profiles)
LEGACY_FALLBACK = False  # legacy FaceMesh + v4 tall crop when FaceLandmarker finds no face (cartoons)
LEGACY_ERR_MAX = 0.15
PAD_TOP, PAD_BOT, PAD_X = 1.0, 0.35, 0.55   # v4 crop


def legacy_mesh(fm, frame, box):
    """v4 path: tall head crop (no resize) -> legacy FaceMesh static mode. Returns (478,2), (478,) or None."""
    H, W = frame.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = max(0, int(box[0] - PAD_X * bw)), max(0, int(box[1] - PAD_TOP * bh))
    x2, y2 = min(W, int(box[2] + PAD_X * bw)), min(H, int(box[3] + PAD_BOT * bh))
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None, None
    r = fm.process(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    if not r.multi_face_landmarks:
        return None, None
    L = np.array([[p.x, p.y, p.z] for p in r.multi_face_landmarks[0].landmark], np.float32)
    cw, ch = x2 - x1, y2 - y1
    return np.stack([x1 + L[:, 0] * cw, y1 + L[:, 1] * ch], 1), L[:, 2] * cw

# ---- v4 drawing style (copied verbatim) ---------------------------------------
mp_fm = mp.solutions.face_mesh
TESS = mp_fm.FACEMESH_TESSELATION
CONT = mp_fm.FACEMESH_CONTOURS
NOSE = getattr(mp_fm, "FACEMESH_NOSE", None)
YELLOW = (0, 255, 255)
TEAL = (220, 255, 30)
IRIS_COLOR = (0, 0, 255)
IRIS_DIAMETER_PX = 16
REF_FACE_W = 350.0
TESS_BASE, CONT_BASE = 1.0, 2.0
IRIS_MIN, IRIS_MAX = 3, 30
SSAA = 4
LEFT_IRIS, RIGHT_IRIS = 468, 473

# MediaPipe 478 -> 68-landmark (dlib order) correspondence
MP68 = [162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389,
        71, 63, 105, 66, 107, 336, 296, 334, 293, 301,
        168, 197, 5, 4, 75, 97, 2, 326, 305,
        33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380,
        61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181,
        78, 82, 13, 312, 308, 317, 14, 87]

# ---- v4 frontal gate (DWPose 68-pt based), unchanged ---------------------------
F_NOSE, F_REYE, F_LEYE = slice(27, 36), slice(36, 42), slice(42, 48)
ES_MIN, ES_BORDER, EBAL_MIN = 0.26, 0.32, 0.16


def is_frontal(kp68, sc68):
    vis = sc68 > KP_THR
    if vis.sum() < 5:
        return False
    xs = kp68[vis, 0]
    fw = float(xs.max() - xs.min())
    if fw < 1.0:
        return False
    rs = sc68[F_REYE] > KP_THR
    ls = sc68[F_LEYE] > KP_THR
    if not (rs.any() and ls.any()):
        return False
    rcx = float(kp68[F_REYE][rs, 0].mean())
    lcx = float(kp68[F_LEYE][ls, 0].mean())
    es = abs(lcx - rcx) / fw
    if es < ES_MIN:
        return False
    if es < ES_BORDER:
        ns = sc68[F_NOSE] > KP_THR
        nx = float(kp68[F_NOSE][ns, 0].mean()) if ns.any() else (lcx + rcx) / 2.0
        dl, dr = abs(nx - lcx), abs(nx - rcx)
        ebal = min(dl, dr) / max(dl, dr) if max(dl, dr) > 1e-6 else 0.0
        if ebal < EBAL_MIN:
            return False
    return True


def draw_faces(ctrl, faces_pts):
    h, w = ctrl.shape[:2]
    S = SSAA
    out = ctrl.copy()
    groups = [(TESS, TEAL, TESS_BASE), (CONT, YELLOW, CONT_BASE)]
    if NOSE:
        groups.append((NOSE, YELLOW, CONT_BASE))
    for pts in faces_pts:
        xs = pts[:, 0]; ys = pts[:, 1]
        fw = xs.max() - xs.min()
        scale = max(0.22, fw / REF_FACE_W)
        idd = min(IRIS_MAX, max(IRIS_MIN, int(round(IRIS_DIAMETER_PX * scale))))
        margin = int(max(idd, CONT_BASE * scale)) + 4
        rx1 = max(0, int(xs.min()) - margin); ry1 = max(0, int(ys.min()) - margin)
        rx2 = min(w, int(xs.max()) + margin); ry2 = min(h, int(ys.max()) + margin)
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 2 or rh < 2:
            continue
        ov = np.zeros((rh * S, rw * S, 3), np.uint8)
        am = np.zeros((rh * S, rw * S), np.uint8)
        ptsS = [(int(round((x - rx1) * S)), int(round((y - ry1) * S))) for x, y in pts]
        for conns, col, base in groups:
            th = max(1, int(round(base * scale)))
            for a, b in conns:
                if a < len(ptsS) and b < len(ptsS):
                    cv2.line(ov, ptsS[a], ptsS[b], col, th * S, cv2.LINE_AA)
                    cv2.line(am, ptsS[a], ptsS[b], 255, th * S, cv2.LINE_AA)
        rr = max(1, idd // 2) * S
        for idx in (LEFT_IRIS, RIGHT_IRIS):
            if idx < len(ptsS):
                cv2.circle(ov, ptsS[idx], rr, IRIS_COLOR, -1, cv2.LINE_AA)
                cv2.circle(am, ptsS[idx], rr, 255, -1, cv2.LINE_AA)
        ovd = cv2.resize(ov, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
        ad = cv2.resize(am, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ad = cv2.merge([ad, ad, ad])
        reg = out[ry1:ry2, rx1:rx2].astype(np.float32)
        out[ry1:ry2, rx1:rx2] = (reg * (1.0 - ad) + ovd * ad).astype(np.uint8)
    return out


# ---- occlusion-aware drawing (for profiles) --------------------------------------
TRIS = np.load(os.path.join(W_DIR, "tris.npy"))          # (898,3) canonical MediaPipe triangles
CONT_SET = {tuple(sorted(e)) for e in CONT} | ({tuple(sorted(e)) for e in NOSE} if NOSE else set())
R_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
L_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
_TRI_OF_V = [[] for _ in range(468)]
for _t, (_a, _b, _c) in enumerate(TRIS):
    for _v in (_a, _b, _c):
        _TRI_OF_V[_v].append(_t)


def draw_faces_3d(ctrl, faces_pts3, fill=True):
    """Draw only camera-facing triangles, far-to-near, each filled black before its
    edges are drawn, so the visible surface hides what is behind it (nose over far
    cheek, far eye hidden on profiles). Same colours / widths / SSAA as v4."""
    h, w = ctrl.shape[:2]
    S = SSAA
    out = ctrl.copy()
    for P in faces_pts3:
        xs, ys, zs = P[:, 0], P[:, 1], P[:, 2]
        fw = xs.max() - xs.min()
        scale = max(0.22, fw / REF_FACE_W)
        idd = min(IRIS_MAX, max(IRIS_MIN, int(round(IRIS_DIAMETER_PX * scale))))
        margin = int(max(idd, CONT_BASE * scale)) + 4
        rx1 = max(0, int(xs.min()) - margin); ry1 = max(0, int(ys.min()) - margin)
        rx2 = min(w, int(xs.max()) + margin); ry2 = min(h, int(ys.max()) + margin)
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 2 or rh < 2:
            continue
        q = np.stack([(xs - rx1) * S, (ys - ry1) * S], 1)
        a = q[TRIS[:, 1]] - q[TRIS[:, 0]]; b = q[TRIS[:, 2]] - q[TRIS[:, 0]]
        front = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 0
        order = np.where(front)[0]
        order = order[np.argsort(-zs[TRIS[order]].mean(1))]          # far -> near
        qi = np.round(q).astype(np.int32)
        ov = np.zeros((rh * S, rw * S, 3), np.uint8)
        am = np.zeros((rh * S, rw * S), np.uint8)
        th_t = max(1, int(round(TESS_BASE * scale))) * S
        th_c = max(1, int(round(CONT_BASE * scale))) * S
        for t in order:
            tri = qi[TRIS[t]]
            if fill:
                cv2.fillConvexPoly(ov, tri, (0, 0, 0), cv2.LINE_AA)
                cv2.fillConvexPoly(am, tri, 0, cv2.LINE_AA)
            for i0, i1 in ((0, 1), (1, 2), (2, 0)):
                e = tuple(sorted((int(TRIS[t, i0]), int(TRIS[t, i1]))))
                col, th = (YELLOW, th_c) if e in CONT_SET else (TEAL, th_t)
                cv2.line(ov, tuple(tri[i0]), tuple(tri[i1]), col, th, cv2.LINE_AA)
                cv2.line(am, tuple(tri[i0]), tuple(tri[i1]), 255, th, cv2.LINE_AA)
        frontset = set(order.tolist())
        rr = max(1, idd // 2) * S
        for ring in (R_EYE_RING, L_EYE_RING):
            inc = {t for v in ring for t in _TRI_OF_V[v]}
            if len(inc & frontset) < 0.5 * len(inc):
                continue                                               # eye faces away -> hidden
            c = P[ring, :2].mean(0)
            iris = min((LEFT_IRIS, RIGHT_IRIS), key=lambda k: np.linalg.norm(P[k, :2] - c))
            cv2.circle(ov, tuple(qi[iris]), rr, IRIS_COLOR, -1, cv2.LINE_AA)
            cv2.circle(am, tuple(qi[iris]), rr, 255, -1, cv2.LINE_AA)
        ovd = cv2.resize(ov, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
        ad = cv2.resize(am, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ad = cv2.merge([ad, ad, ad])
        reg = out[ry1:ry2, rx1:rx2].astype(np.float32)
        out[ry1:ry2, rx1:rx2] = (reg * (1.0 - ad) + ovd * ad).astype(np.uint8)
    return out


# ---- helpers --------------------------------------------------------------------
import tddfa   # noqa: E402
import hybrid  # noqa: E402
hybrid.MP68 = MP68
MP_IDS = hybrid.vertex_map(MP68)
_TDDFA = {}


def _tddfa_session(gpu):
    if gpu not in _TDDFA:
        _TDDFA[gpu] = tddfa.session(gpu)
    return _TDDFA[gpu]


def make_dwpose(gpu):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    prov = [("CUDAExecutionProvider", {"device_id": int(gpu)}), "CPUExecutionProvider"]
    return (ort.InferenceSession(YOLOX, sess_options=so, providers=prov),
            ort.InferenceSession(DWPOSE, sess_options=so, providers=prov))


def read_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def face_box(kp68, sc68):
    v = sc68 > KP_THR
    if v.sum() < 5:
        return None
    p = kp68[v]
    x1, y1 = p.min(0); x2, y2 = p.max(0)
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None
    return np.array([x1, y1, x2, y2], np.float32)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def build_tracks(dets, n):
    """dets[i] = list of (box, kp68, sc68). Greedy IoU tracking."""
    tracks = []   # dict(last_box, last_i, frames{i: (box,kp,sc)})
    for i in range(n):
        cand = sorted(range(len(dets[i])), key=lambda k: -float(dets[i][k][2].mean()))
        used = set()
        for k in cand:
            box = dets[i][k][0]
            best, bt = 0.25, None
            for t in tracks:
                if t["last_i"] < i - 8 or i in t["frames"] or id(t) in used:
                    continue
                s = iou(box, t["last_box"])
                if s > best:
                    best, bt = s, t
            if bt is None:
                bt = {"frames": {}}
                tracks.append(bt)
            bt["frames"][i] = dets[i][k]
            bt["last_box"] = box; bt["last_i"] = i
            used.add(id(bt))
    return [t for t in tracks if len(t["frames"]) >= MIN_RUN]


def smooth_series(idx, vals, sigma):
    """Gaussian-smooth vals over contiguous runs of idx (zero-phase)."""
    out = vals.copy()
    if len(idx) == 0:
        return out
    starts = [0] + [j for j in range(1, len(idx)) if idx[j] != idx[j - 1] + 1] + [len(idx)]
    for a, b in zip(starts[:-1], starts[1:]):
        if b - a >= 3:
            out[a:b] = gaussian_filter1d(vals[a:b], sigma, axis=0, mode="nearest")
    return out


def similarity(src, dst):
    """Umeyama similarity dst ~ s R src + t (2D). Returns s, R, t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    d = np.sign(np.linalg.det(U @ Vt))
    D = np.diag([1.0, d])
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / ((a ** 2).sum() / len(src))
    t = mu_d - s * R @ mu_s
    return s, R, t


def temporal_clean(pts, valid):
    """pts: (T,478,2) with valid mask (T,). Gap-fill, drop short runs, smooth."""
    T = len(valid)
    valid = valid.copy()
    # fill short gaps
    i = 0
    while i < T:
        if not valid[i]:
            j = i
            while j < T and not valid[j]:
                j += 1
            if 0 < i and j < T and (j - i) <= GAP_FILL:
                for k in range(i, j):
                    w = (k - i + 1) / (j - i + 1)
                    pts[k] = (1 - w) * pts[i - 1] + w * pts[j]
                valid[i:j] = True
            i = j
        else:
            i += 1
    # drop short runs
    i = 0
    while i < T:
        if valid[i]:
            j = i
            while j < T and valid[j]:
                j += 1
            if j - i < MIN_RUN:
                valid[i:j] = False
            i = j
        else:
            i += 1
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return pts, valid
    ref = pts[idx].mean(0)
    ref = ref - ref.mean(0)
    params = np.zeros((len(idx), 4)); resid = np.zeros((len(idx), 478, 2))
    for n, k in enumerate(idx):
        s, R, t = similarity(ref, pts[k])
        ang = np.arctan2(R[1, 0], R[0, 0])
        params[n] = [np.log(s), ang, t[0], t[1]]
        Rinv = R.T
        resid[n] = ((pts[k] - t) @ Rinv.T) / s - ref
    params[:, 1] = np.unwrap(params[:, 1])
    params = smooth_series(idx, params, SIG_RIGID)
    resid = smooth_series(idx, resid, SIG_LOCAL)
    for n, k in enumerate(idx):
        s = np.exp(params[n, 0]); a = params[n, 1]
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        pts[k] = (s * (ref + resid[n])) @ R.T + params[n, 2:]
    return pts, valid


def clean_z(zs, raw_mask, valid):
    """Same gap filling as x/y (linear between raw frames), then zero-phase smoothing."""
    raw = np.where(raw_mask)[0]
    out = np.zeros_like(zs)
    if len(raw) == 0:
        return out
    for k in np.where(valid)[0]:
        if raw_mask[k]:
            out[k] = zs[k]
        else:
            a = raw[raw < k]; b = raw[raw > k]
            if len(a) and len(b):
                w = (k - a[-1]) / (b[0] - a[-1])
                out[k] = (1 - w) * zs[a[-1]] + w * zs[b[0]]
            else:
                out[k] = zs[a[-1]] if len(a) else zs[b[0]]
    idx = np.where(valid)[0]
    out[idx] = smooth_series(idx, out[idx], SIG_LOCAL * 1.5)
    return out


def process(video, base, out_ctrl, out_npz, out_preview, gpu, det_sess=None, pose_sess=None):
    t0 = time.time()
    frames = read_frames(video)
    bases = read_frames(base) if base else None
    n = len(frames) if bases is None else min(len(frames), len(bases))
    H, W = frames[0].shape[:2]
    if det_sess is None:
        det_sess, pose_sess = make_dwpose(gpu)

    # pass 1: DWPose every frame
    dets = []
    for i in range(n):
        f = frames[i]
        boxes = onnxdet.inference_detector(det_sess, f)
        cur = []
        if len(boxes):
            kpts, scores = onnxpose.inference_pose(pose_sess, boxes, f)
            for p in range(kpts.shape[0]):
                kp68, sc68 = kpts[p, 23:91].astype(np.float32), scores[p, 23:91].astype(np.float32)
                b = face_box(kp68, sc68)
                if b is not None:
                    cur.append((b, kp68, sc68))
        dets.append(cur)
    t1 = time.time()

    tracks = build_tracks(dets, n)
    all_pts, all_valid, all_dwr, all_dwc, stats = [], [], [], [], []
    base_opts = mp_tasks.BaseOptions(model_asset_path=FL_TASK)
    for tr in tracks:
        fidx = np.array(sorted(tr["frames"]))
        boxes = np.stack([tr["frames"][i][0] for i in fidx])
        cx = (boxes[:, 0] + boxes[:, 2]) / 2; cy = (boxes[:, 1] + boxes[:, 3]) / 2
        bw = boxes[:, 2] - boxes[:, 0]; bh = boxes[:, 3] - boxes[:, 1]
        geo = np.stack([cx, cy - CROP_UP * bh, np.maximum(bw, bh)], 1)
        geo = smooth_series(fidx, geo, 2.0)
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=base_opts, running_mode=mp_vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3)
        pts = np.zeros((n, 478, 2), np.float32); valid = np.zeros(n, bool)
        zs = np.zeros((n, 478), np.float32)
        dw_r = np.full(n, np.nan, np.float32)
        dw_conf = np.zeros(n, np.float32)
        errs = []
        n_legacy = 0
        with mp_vision.FaceLandmarker.create_from_options(opts) as lm, \
                mp_fm.FaceMesh(static_image_mode=True, refine_landmarks=True, max_num_faces=1,
                               min_detection_confidence=0.3) as legacy:
            for j, i in enumerate(fidx):
                _, kp68, sc68 = tr["frames"][i]
                dw_w = float(np.linalg.norm(kp68[48] - kp68[54])) + 1e-6
                dw_r[i] = float(np.linalg.norm(kp68[62] - kp68[66])) / dw_w
                dw_conf[i] = float(min(sc68[48], sc68[54], sc68[62], sc68[66]))
                side = CROP_SCALE * geo[j, 2]
                x0, y0 = geo[j, 0] - side / 2, geo[j, 1] - side / 2
                s = CROP_RES / side
                M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
                crop = cv2.warpAffine(frames[i], M, (CROP_RES, CROP_RES), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT)
                img = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                r = lm.detect_for_video(img, int(round(i * 1000.0 / FPS)))
                vis = sc68 > KP_THR
                fw = max(1.0, float(kp68[vis, 0].max() - kp68[vis, 0].min()))
                ok = False
                if r.face_landmarks:
                    L = np.array([[p.x, p.y, p.z] for p in r.face_landmarks[0]], np.float32)
                    P = np.stack([x0 + L[:, 0] * side, y0 + L[:, 1] * side], 1)
                    err = float(np.linalg.norm(P[MP68][vis] - kp68[vis], axis=1).mean() / fw)
                    errs.append(err)
                    if err <= FIT_ERR_MAX and (not FRONTAL_GATE or is_frontal(kp68, sc68)):
                        pts[i] = P; zs[i] = L[:, 2] * side; valid[i] = True; ok = True
                if not ok and LEGACY_FALLBACK:
                    # fallback 1: legacy FaceMesh on the v4-style tall crop (its detector finds far more
                    # cartoon / stylised faces than FaceLandmarker); fallback 2 (below): 3DDFA_V2
                    P2, z2 = legacy_mesh(legacy, frames[i], tr["frames"][i][0])
                    if P2 is not None:
                        err2 = float(np.linalg.norm(P2[MP68][vis] - kp68[vis], axis=1).mean() / fw)
                        if err2 <= LEGACY_ERR_MAX:
                            pts[i] = P2; zs[i] = z2; valid[i] = True; n_legacy += 1
        raw_valid = valid.sum()
        n_dd = 0
        if HYBRID and len(fidx):
            # 3DDFA_V2 branch: run on every frame of the track (needed for identity correction
            # and cross-fades), converted to the MediaPipe 478 topology, merged where MP failed.
            dd = np.zeros((n, 478, 3), np.float32); dv = np.zeros(n, bool)
            dR = np.tile(np.eye(3, dtype=np.float32), (n, 1, 1))
            sess = _tddfa_session(gpu)
            for i in fidx:
                box, kp68, sc68 = tr["frames"][i]
                param, roi = tddfa.fit(sess, frames[i], box, 2)
                l68 = tddfa.sparse68(param, roi)
                vis = sc68 > KP_THR
                fw = max(1.0, float(kp68[vis, 0].max() - kp68[vis, 0].min()))
                if np.linalg.norm(l68[vis, :2] - kp68[vis], axis=1).mean() / fw > DD_ERR_MAX:
                    continue
                ae = hybrid.fit_expression(param, roi, kp68, sc68)
                dd[i] = hybrid.bfm_to_mp(tddfa.dense(param, roi, ae), MP_IDS); dv[i] = True
                dR[i] = hybrid.head_frame(param)
            mp3 = np.concatenate([pts, zs[:, :, None]], 2)
            merged, mval, src, _ = hybrid.merge_track(mp3, valid, dd, dv, dR)
            n_dd = int((src == 2).sum())
            pts, zs, valid = merged[:, :, :2].copy(), merged[:, :, 2].copy(), mval
        raw_mask = valid.copy()
        pts, valid = temporal_clean(pts, valid)
        zs = clean_z(zs, raw_mask, valid)
        all_pts.append(np.concatenate([pts, zs[:, :, None]], 2)); all_valid.append(valid)
        all_dwr.append(dw_r); all_dwc.append(dw_conf)
        stats.append((len(fidx), int(raw_valid) - n_legacy, n_legacy, n_dd, int(valid.sum()),
                      float(np.median(errs)) if errs else -1.0))
    t2 = time.time()

    # render
    def encoder(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W - W % 2}x{H - H % 2}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", path],
            stdin=subprocess.PIPE)
    enc = encoder(out_ctrl) if out_ctrl else None
    pre = encoder(out_preview) if out_preview else None
    black = np.zeros((H, W, 3), np.uint8)
    for i in range(n):
        faces = [p[i] for p, v in zip(all_pts, all_valid) if v[i]]
        if enc:
            canvas = bases[i] if bases is not None else black   # no base -> pure mesh on black
            o = draw_faces(canvas, [f[:, :2] for f in faces]) if faces else canvas
            enc.stdin.write(o[:H - H % 2, :W - W % 2].tobytes())
        if pre:
            o = draw_faces(frames[i], [f[:, :2] for f in faces]) if faces else frames[i]
            pre.stdin.write(o[:H - H % 2, :W - W % 2].tobytes())
    for e in (enc, pre):
        if e:
            e.stdin.close(); e.wait()
    if out_npz:
        os.makedirs(os.path.dirname(out_npz), exist_ok=True)
        np.savez_compressed(out_npz,
                            pts=np.stack(all_pts) if all_pts else np.zeros((0, n, 478, 3), np.float32),
                            valid=np.stack(all_valid) if all_valid else np.zeros((0, n), bool),
                            dw_r=np.stack(all_dwr) if all_dwr else np.zeros((0, n), np.float32),
                            dw_conf=np.stack(all_dwc) if all_dwc else np.zeros((0, n), np.float32),
                            fps=FPS, frame_size=np.array([W, H]))
    t3 = time.time()
    return {"frames": n, "tracks": stats, "t_dwpose": t1 - t0, "t_mesh": t2 - t1, "t_render": t3 - t2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--base", default=None, help="composite_v3_face.mp4 (step-2 base)")
    ap.add_argument("--out-ctrl", default=None)
    ap.add_argument("--out-npz", default=None)
    ap.add_argument("--out-preview", default=None)
    ap.add_argument("--gpu", default="3")
    a = ap.parse_args()
    r = process(a.video, a.base, a.out_ctrl, a.out_npz, a.out_preview, a.gpu)
    print(r)


if __name__ == "__main__":
    main()
