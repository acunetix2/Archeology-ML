"""Sliding-window inference over a cached scene with smooth blending and 8x dihedral TTA."""
from __future__ import annotations

import time

import numpy as np
import torch

from .data import MEAN, STD


def _window(tile: int, overlap: int) -> np.ndarray:
    """2-D blending weight: flat centre, raised-cosine taper over the overlap."""
    w = np.ones(tile, np.float32)
    if overlap > 0:
        t = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, overlap + 2)[1:-1])
        w[:overlap] = t
        w[-overlap:] = t[::-1]
    return np.outer(w, w) + 1e-4


def _tta_forward(model, x, tta: bool):
    if not tta:
        return model(x)
    acc = 0
    for k in range(4):
        for flip in (False, True):
            xi = torch.rot90(x, k, (2, 3))
            if flip:
                xi = torch.flip(xi, (3,))
            y = model(xi)
            if flip:
                y = torch.flip(y, (3,))
            acc = acc + torch.rot90(y, -k, (2, 3))
    return acc / 8


@torch.no_grad()
def predict_scene(model, scene, tile=1024, overlap=256, tta=True, batch=4, device="cpu",
                  cols=None, amp=False, log=print):
    """Returns (prob, dist) float16 arrays (H, W). `cols` optionally restricts to a column mask
    (used for validation on the held-out strip). Logits are averaged before the sigmoid."""
    model.eval()
    H, W = scene.shape
    tile = int(tile) // 32 * 32
    stride = tile - overlap
    valid = np.asarray(scene.valid)
    c_lo, c_hi = 0, W
    if cols is not None:
        idx = np.nonzero(cols)[0]
        c_lo, c_hi = max(0, idx.min() - overlap), min(W, idx.max() + 1 + overlap)
    ys = list(range(0, max(1, H - overlap), stride))
    xs = list(range(c_lo, max(c_lo + 1, c_hi - overlap), stride))
    jobs = []
    for y in ys:
        for x in xs:
            if valid[y:y + tile, x:x + tile].any():
                jobs.append((y, x))
    acc = None
    wsum = np.zeros((H, W), np.float32)
    win = _window(tile, overlap)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    t0 = time.time()
    for b in range(0, len(jobs), batch):
        chunk = jobs[b:b + batch]
        arr = np.zeros((len(chunk), tile, tile, 3), np.uint8)
        for i, (y, x) in enumerate(chunk):
            a = np.asarray(scene.rgb[y:y + tile, x:x + tile])
            ph, pw = tile - a.shape[0], tile - a.shape[1]
            if ph or pw:  # reflect-pad partial edge tiles instead of feeding black
                mode = "reflect" if min(a.shape[:2]) > max(ph, pw) else "edge"
                a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode=mode)
            arr[i] = a
        xb = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float().div_(255)
        xb = (xb - mean) / std
        with torch.autocast(device_type="cuda", enabled=amp and str(device).startswith("cuda")):
            out = _tta_forward(model, xb, tta).float().cpu().numpy()
        if acc is None:
            acc = np.zeros((out.shape[1], H, W), np.float32)
        for i, (y, x) in enumerate(chunk):
            h, w = min(tile, H - y), min(tile, W - x)
            acc[:, y:y + h, x:x + w] += out[i, :, :h, :w] * win[:h, :w]
            wsum[y:y + h, x:x + w] += win[:h, :w]
        if log and (b // batch) % 20 == 0:
            log(f"  infer {min(b + batch, len(jobs))}/{len(jobs)} tiles, {time.time() - t0:.0f}s")
    acc /= np.maximum(wsum, 1e-6)
    prob = 1 / (1 + np.exp(-acc[0]))
    dist = 1 / (1 + np.exp(-acc[1])) if acc.shape[0] > 1 else prob
    prob[~valid] = 0
    dist[~valid] = 0
    return prob.astype(np.float16), dist.astype(np.float16)
