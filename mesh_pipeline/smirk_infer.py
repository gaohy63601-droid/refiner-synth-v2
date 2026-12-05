"""Minimal SMIRK inference (encoder + FLAME; no renderer/generator).
Checkpoint loaded with weights_only=True; FLAME / 68-pt embedding from the clean files made with
a restricted unpickler; eyelid + MediaPipe embeddings in the repo are plain arrays."""
import os
import sys

import cv2
import numpy as np
import torch
from skimage.transform import estimate_transform

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "third_party_smirk")
sys.path.insert(0, REPO)
import src.smirk_encoder as se  # noqa: E402
_orig_bb = se.create_backbone
se.create_backbone = lambda name, pretrained=False: _orig_bb(name, False)   # weights come from the checkpoint
from src.FLAME.FLAME import FLAME  # noqa: E402

CKPT = os.path.join(HERE, "weights/smirk/SMIRK_em1.pt")
FLAME_PKL = os.path.join(HERE, "weights/spectre/data/generic_model_clean.pkl")
LMK_EMB = os.path.join(HERE, "weights/spectre/data/landmark_embedding_clean.npy")


def orth_proj(X, cam):
    cam = cam.view(-1, 1, 3)
    Xt = X[:, :, :2] + cam[:, :, 1:]
    return torch.cat([cam[:, :, 0:1] * Xt, X[:, :, 2:]], 2)


class Smirk:
    def __init__(self, device="cuda"):
        self.device = device
        self.enc = se.SmirkEncoder().to(device).eval()
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
        self.enc.load_state_dict({k.replace("smirk_encoder.", ""): v for k, v in ck.items() if "smirk_encoder" in k})
        cwd = os.getcwd(); os.chdir(REPO)            # FLAME reads assets/*eyelid*.npy and the MP embedding relatively
        try:
            self.flame = FLAME(flame_model_path=FLAME_PKL, flame_lmk_embedding_path=LMK_EMB).to(device).eval()
        finally:
            os.chdir(cwd)
        self.faces = self.flame.faces_tensor.cpu().numpy()

    @staticmethod
    def crop_tform(lmk, scale=1.4, size=224):
        l, r = lmk[:, 0].min(), lmk[:, 0].max(); t, b = lmk[:, 1].min(), lmk[:, 1].max()
        old = (r - l + b - t) / 2; c = np.array([r - (r - l) / 2, b - (b - t) / 2]); s = int(old * scale)
        src = np.array([[c[0] - s / 2, c[1] - s / 2], [c[0] - s / 2, c[1] + s / 2], [c[0] + s / 2, c[1] - s / 2]])
        return estimate_transform("similarity", src, np.array([[0, 0], [0, size - 1], [size - 1, 0]]))

    @torch.no_grad()
    def run(self, frames, lmks, batch=64):
        """frames: list of BGR; lmks: (T,K,2) MediaPipe landmarks of one person (used for the crop).
        Returns FLAME params, local vertices (T,5023,3) and image-space vertices (T,5023,3)."""
        T = len(frames)
        tf = [self.crop_tform(l) for l in lmks]
        outs = []
        for a in range(0, T, batch):
            crops = np.stack([cv2.warpAffine(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB), tf[i].params[:2].astype(np.float32),
                                             (224, 224), flags=cv2.INTER_LINEAR) for i in range(a, min(T, a + batch))])
            x = torch.from_numpy(crops).permute(0, 3, 1, 2).float().to(self.device) / 255.0
            o = self.enc(x)
            fo = self.flame(o)
            v = fo["vertices"]
            tv = orth_proj(v, o["cam"]); tv[:, :, 1:] = -tv[:, :, 1:]
            outs.append({k: t.detach().cpu().numpy() for k, t in
                         [("verts_local", v), ("verts_crop", tv), ("exp", o["expression_params"]), ("jaw", o["jaw_params"]),
                          ("eyelid", o["eyelid_params"]), ("pose", o["pose_params"]), ("cam", o["cam"]), ("shape", o["shape_params"])]})
        res = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
        img = np.empty_like(res["verts_crop"])
        for i in range(T):
            xy = (res["verts_crop"][i, :, :2] + 1) * 224 / 2
            h = np.concatenate([xy, np.ones((len(xy), 1))], 1) @ np.linalg.inv(tf[i].params).T
            img[i, :, :2] = h[:, :2]; img[i, :, 2] = res["verts_crop"][i, :, 2] * 224 / 2 / tf[i].scale
        res["verts"] = img
        return res
