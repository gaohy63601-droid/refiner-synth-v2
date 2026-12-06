#!/usr/bin/env python3
"""Self-contained vectorized GPU SyncNet v2 inline quality gate for worker_viddub_v2.py and worker_pr_v2.py."""
import math
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import python_speech_features
import torch
import torch.nn as nn
from scipy.io import wavfile


class SyncNetV2Model(nn.Module):
    def __init__(self, num_layers_in_fc_layers: int = 1024):
        super().__init__()
        self.netcnnaud = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 1), stride=(1, 1)),
            nn.Conv2d(64, 192, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(1, 2)),
            nn.Conv2d(192, 384, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2)),
            nn.Conv2d(256, 512, kernel_size=(5, 4), padding=(0, 0)),
            nn.BatchNorm2d(512),
            nn.ReLU(),
        )
        self.netfcaud = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, num_layers_in_fc_layers),
        )
        self.netfclip = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, num_layers_in_fc_layers),
        )
        self.netcnnlip = nn.Sequential(
            nn.Conv3d(3, 96, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=0),
            nn.BatchNorm3d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
            nn.Conv3d(96, 256, kernel_size=(1, 5, 5), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm2d(256) if False else nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.Conv3d(256, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2)),
            nn.Conv3d(256, 512, kernel_size=(1, 6, 6), padding=0),
            nn.BatchNorm3d(512),
            nn.ReLU(inplace=True),
        )

    def forward_aud(self, x):
        return self.netfcaud(self.netcnnaud(x).view(x.size(0), -1))

    def forward_lip(self, x):
        return self.netfclip(self.netcnnlip(x).view(x.size(0), -1))


def find_syncnet_weight(data_root: Path | None = None) -> Path | None:
    cands = []
    if os.environ.get("SYNCNET_WEIGHT"):
        cands.append(Path(os.environ["SYNCNET_WEIGHT"]))
    if data_root is not None:
        cands.append(Path(data_root) / "weights" / "syncnet_v2.model")
    cands.append(Path("/ssd_data/ghy/third_party/LatentSync/checkpoints/auxiliary/syncnet_v2.model"))
    for p in cands:
        if p.exists():
            return p
    return None


class SyncNetGate:
    """Fast GPU SyncNet v2 scorer (~0.15s/clip, ~0.25GB VRAM) for inline audio-visual sync verification."""

    def __init__(self, weight_path: Path, device: str = "cuda"):
        self.device = device
        self.net = SyncNetV2Model(1024).to(device)
        sd = torch.load(str(weight_path), map_location=device, weights_only=False)
        self.net.load_state_dict({(k[6:] if k.startswith("__S__.") else k): v for k, v in sd.items()}, strict=True)
        self.net.eval()

    @staticmethod
    def _frames_24_to_25_bgr224(frames, is_rgb: bool) -> np.ndarray | None:
        if len(frames) < 10:
            return None
        n25 = int(round(len(frames) * 25.0 / 24.0))
        idx = np.clip(np.round(np.arange(n25) * 24.0 / 25.0).astype(int), 0, len(frames) - 1)
        rsz = []
        for i in idx:
            f = frames[i]
            if is_rgb:
                f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
            rsz.append(cv2.resize(f, (224, 224)))
        arr = np.stack(rsz, axis=3)  # (224, 224, 3, T)
        return np.transpose(arr, (2, 3, 0, 1))[None].astype(np.float32)  # (1, 3, T, 224, 224)

    @staticmethod
    def _read_audio_16k(audio_source: Path) -> tuple[int, np.ndarray]:
        if audio_source.suffix.lower() == ".wav":
            sr, wav = wavfile.read(str(audio_source))
            if wav.ndim > 1:
                wav = wav.mean(axis=1).astype(np.int16)
            return sr, wav
        raw = subprocess.check_output([
            "ffmpeg", "-loglevel", "error", "-nostdin", "-threads", "1",
            "-i", str(audio_source), "-t", "4.46",
            "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
        ])
        return 16000, np.frombuffer(raw, dtype=np.int16)

    @torch.no_grad()
    def score_frames_and_audio(
        self,
        frames,
        audio_source: Path,
        is_rgb: bool = True,
        vshift: int = 15,
    ) -> dict | None:
        im = self._frames_24_to_25_bgr224(frames, is_rgb=is_rgb)
        if im is None:
            return None
        sr, audio = self._read_audio_16k(Path(audio_source))
        if len(audio) < 640 * 10:
            return None
        mfcc = np.stack([np.array(i) for i in zip(*python_speech_features.mfcc(audio, sr))])
        cc = mfcc[None, None].astype(np.float32)
        min_len = min(im.shape[2], math.floor(len(audio) / 640))
        last = min_len - 5
        if last <= 5:
            return None

        imtv = torch.from_numpy(im).to(self.device)
        cct = torch.from_numpy(cc).to(self.device)
        im_in = torch.cat([imtv[:, :, vf : vf + 5, :, :] for vf in range(last)], 0)
        cc_in = torch.cat([cct[:, :, :, vf * 4 : vf * 4 + 20] for vf in range(last)], 0)
        im_feat = self.net.forward_lip(im_in)
        cc_feat = self.net.forward_aud(cc_in)

        win = vshift * 2 + 1
        cc_pad = torch.nn.functional.pad(cc_feat, (0, 0, vshift, vshift))
        cc_win = cc_pad.unfold(0, win, 1).permute(0, 2, 1)
        dists = torch.linalg.vector_norm(im_feat.unsqueeze(1) - cc_win, dim=-1)
        mean_dists = dists.mean(dim=0)
        min_dist, minidx = torch.min(mean_dists, 0)
        return {
            "offset": int((vshift - minidx).item()),
            "min_dist": round(float(min_dist.item()), 4),
            "conf": round(float((torch.median(mean_dists) - min_dist).item()), 4),
        }
