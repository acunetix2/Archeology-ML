"""Weak (pseudo) labels for stone field-wall boundaries, with no human annotation.

The walls at Engaruka are lines of dark, shadow-casting stones 0.4-1.5 m wide on lighter soil.
Response map (per pixel, computed in overlapping tiles):

  1. darkness   D = (local background - luminance) / robust local contrast
  2. ridge      S = multi-scale Sato tubeness of dark ridges (scale-normalised Hessian)
  3. linearity  R = max over 16 orientations of the mean of (S * D+) along a 2 m line segment;
                isolated stones / pebbles score low, continuous walls score high.

Labels (uint8): 1 = wall, 0 = background, 255 = ignore (uncertain / nodata).
  - wall: hysteresis-thresholded R (global quantiles), components kept only if their skeleton
    is long (>= min_length_m) and they are thin (area / skeleton length <= max_width_m), which
    removes termite mounds, bushes, rock piles and shadows.
  - background: R below neg_quantile, away from any candidate, not nodata.
  - everything else is ignored, so the network is never forced to fit uncertain pixels.
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sato
from skimage.morphology import skeletonize

from .raster import Scene, write_geotiff

IGNORE = 255


def luminance(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32) / 255.0
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def excess_green(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32) + 1.0
    s = f.sum(-1)
    r, g, b = f[..., 0] / s, f[..., 1] / s, f[..., 2] / s
    return 2 * g - r - b


def _line_kernels(length_px: int, n: int = 16):
    ks = []
    L = max(3, int(length_px) | 1)
    c = L // 2
    for i in range(n):
        th = math.pi * i / n
        k = np.zeros((L, L), np.float32)
        dx, dy = math.cos(th), math.sin(th)
        cv2.line(k, (int(round(c - dx * c)), int(round(c - dy * c))),
                 (int(round(c + dx * c)), int(round(c + dy * c))), 1.0, 1, cv2.LINE_AA)
        ks.append(k / k.sum())
    return ks


def response_tile(rgb: np.ndarray, valid: np.ndarray, gsd: float, cfg) -> np.ndarray:
    L = luminance(rgb)
    # fill nodata with the valid mean so filters do not ring at the mosaic edge
    if (~valid).any():
        L = L.copy()
        L[~valid] = float(L[valid].mean()) if valid.any() else 0.5
    bg_px = cfg.background_m / gsd
    bg = cv2.GaussianBlur(L, (0, 0), bg_px)
    D = bg - L
    # robust local contrast: smoothed absolute deviation
    mad = cv2.GaussianBlur(np.abs(D), (0, 0), bg_px * 2) + 1e-3
    Dn = D / mad
    sig = [max(0.7, s / gsd) for s in cfg.sigmas_m]
    S = sato(L, sigmas=sig, black_ridges=True, mode="reflect").astype(np.float32)
    S /= (np.percentile(S[valid], 99) + 1e-6) if valid.any() else 1.0
    F = S * np.clip(Dn, 0, None)
    F = cv2.GaussianBlur(F, (0, 0), max(0.5, sig[0] * 0.5))
    R = np.max(np.stack([cv2.filter2D(F, -1, k, borderType=cv2.BORDER_REFLECT)
                         for k in _line_kernels(2.0 / gsd)]), 0)
    # keep the line response sharp across the wall (product with the local feature)
    R = np.sqrt(np.clip(R, 0, None) * np.clip(F, 0, None))
    R[~valid] = 0
    return R


def compute_response(scene: Scene, cfg, tile: int = 2048, log=print) -> np.ndarray:
    H, W = scene.shape
    margin = int(math.ceil(max(cfg.background_m * 3, 3.0) / scene.gsd))
    out = np.zeros((H, W), np.float32)
    n = 0
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            r1, c1 = min(H, r0 + tile), min(W, c0 + tile)
            if not scene.valid[r0:r1, c0:c1].any():
                continue
            R0, C0 = max(0, r0 - margin), max(0, c0 - margin)
            R1, C1 = min(H, r1 + margin), min(W, c1 + margin)
            rgb = np.asarray(scene.rgb[R0:R1, C0:C1])
            val = np.asarray(scene.valid[R0:R1, C0:C1])
            if val.sum() < 100:
                continue
            resp = response_tile(rgb, val, scene.gsd, cfg)
            out[r0:r1, c0:c1] = resp[r0 - R0:r1 - R0, c0 - C0:c1 - C0]
            n += 1
    log(f"response computed on {n} tiles")
    return out


def mound_mask(scene: Scene, cfg, tile: int = 2048) -> np.ndarray:
    """Termite mounds: bright, compact cones 0.5-3 m across that cast a dark shadow which the
    ridge filter mistakes for a wall. Detected as compact blobs much brighter than the local
    background, then buffered by `mound_buffer_m` to swallow the shadow. They become explicit
    negatives."""
    gsd = scene.gsd
    H, W = scene.shape
    margin = int(math.ceil(12.0 / gsd))
    bright = np.zeros((H, W), bool)
    for r0 in range(0, H, tile):
        for c0 in range(0, W, tile):
            r1, c1 = min(H, r0 + tile), min(W, c0 + tile)
            R0, C0, R1, C1 = max(0, r0 - margin), max(0, c0 - margin), min(H, r1 + margin), min(W, c1 + margin)
            val = np.asarray(scene.valid[R0:R1, C0:C1])
            if not val[r0 - R0:r1 - R0, c0 - C0:c1 - C0].any():
                continue
            L = luminance(np.asarray(scene.rgb[R0:R1, C0:C1]))
            L[~val] = float(L[val].mean())
            d = L - cv2.GaussianBlur(L, (0, 0), 3.0 / gsd)
            z = d / (cv2.GaussianBlur(np.abs(d), (0, 0), 6.0 / gsd) + 1e-3)
            b = (cv2.GaussianBlur(z, (0, 0), max(0.7, 0.15 / gsd)) > cfg.mound_z) & val
            bright[r0:r1, c0:c1] = b[r0 - R0:r1 - R0, c0 - C0:c1 - C0]
    lab, n = ndi.label(bright)
    if n == 0:
        return bright
    area = ndi.sum_labels(bright, lab, np.arange(1, n + 1)) * gsd * gsd
    keep = np.zeros(n + 1, bool)
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        h, w = (sl[0].stop - sl[0].start) * gsd, (sl[1].stop - sl[1].start) * gsd
        a = area[k - 1]
        keep[k] = (cfg.mound_area_m2[0] <= a <= cfg.mound_area_m2[1] and max(h, w) <= cfg.mound_max_extent_m
                   and a / (h * w + 1e-9) > 0.45)
    m = keep[lab]
    return ndi.binary_dilation(m, iterations=max(1, int(cfg.mound_buffer_m / gsd)))


def labels_from_response(R: np.ndarray, scene: Scene, cfg, log=print):
    gsd = scene.gsd
    valid = np.asarray(scene.valid)
    vals = R[valid]
    hi = float(np.quantile(vals, cfg.pos_quantile))
    lo_seed = float(np.quantile(vals, cfg.grow_quantile))
    neg_thr = float(np.quantile(vals, cfg.neg_quantile))
    log(f"thresholds: pos {hi:.4f}, grow {lo_seed:.4f}, neg {neg_thr:.4f}")

    # vegetation mask (bushes / acacia): excess-green, smoothed
    exg = np.zeros(R.shape, np.float32)
    step = 2048
    for r0 in range(0, R.shape[0], step):
        exg[r0:r0 + step] = excess_green(np.asarray(scene.rgb[r0:r0 + step]))
    veg = cv2.GaussianBlur(exg, (0, 0), max(1.0, 0.15 / gsd)) > cfg.exg_veg
    veg = ndi.binary_opening(veg, iterations=1)
    veg = ndi.binary_dilation(veg, iterations=max(1, int(cfg.veg_buffer_m / gsd)))  # include cast shadows

    mounds = mound_mask(scene, cfg) if cfg.get("mound_z") else np.zeros(R.shape, bool)
    log(f"termite mounds / bright blobs masked: {ndi.label(mounds)[1]}")

    # hysteresis: strong seeds grown into the weaker connected response
    weak = (R >= lo_seed) & valid & ~veg & ~mounds
    strong = (R >= hi) & weak
    lab, n = ndi.label(weak, structure=np.ones((3, 3)))
    keep_ids = np.unique(lab[strong])
    cand = np.isin(lab, keep_ids[keep_ids > 0])
    cand = ndi.binary_closing(cand, iterations=1) & valid

    # component shape filter: long and thin
    lab, n = ndi.label(cand, structure=np.ones((3, 3)))
    if n == 0:
        raise RuntimeError("no candidate boundaries found - check thresholds")
    skel = skeletonize(cand)
    area = ndi.sum_labels(cand, lab, index=np.arange(1, n + 1))
    slen = ndi.sum_labels(skel, lab, index=np.arange(1, n + 1)) * gsd * 1.12  # diag correction
    width = area * gsd * gsd / np.maximum(slen, 1e-6)
    ok = (slen >= cfg.min_length_m) & (width <= cfg.max_width_m)
    lut = np.zeros(n + 1, bool)
    lut[1:] = ok
    pos = lut[lab]
    log(f"candidates {n}, kept {int(ok.sum())} line components "
        f"({pos.sum() / valid.sum() * 100:.2f}% of valid area)")

    band = int(math.ceil(cfg.ignore_band_m / gsd))
    near_cand = ndi.binary_dilation(cand | pos, iterations=max(1, band))
    lbl = np.full(R.shape, IGNORE, np.uint8)
    neg = valid & (R < neg_thr) & ~near_cand
    neg |= valid & veg & ~near_cand            # bushes are explicit negatives (common false positives)
    lbl[neg] = 0
    lbl[valid & mounds] = 0                    # mounds + their shadow are never walls
    lbl[pos] = 1
    log(f"label fractions: pos {np.mean(lbl[valid] == 1):.3f}, neg {np.mean(lbl[valid] == 0):.3f}, "
        f"ignore {np.mean(lbl[valid] == IGNORE):.3f}")
    return lbl, veg


def build_pseudo_labels(scene: Scene, cfg, out_dir: str, log=print, write_tif=True):
    os.makedirs(out_dir, exist_ok=True)
    p = cfg.pseudo
    rp = os.path.join(out_dir, "response.npy")
    if os.path.exists(rp):
        R = np.load(rp).astype(np.float32)
    else:
        R = compute_response(scene, p, log=log)
    lbl, veg = labels_from_response(R, scene, p, log=log)
    np.save(os.path.join(out_dir, "response.npy"), R.astype(np.float16))
    np.save(os.path.join(out_dir, "labels.npy"), lbl)
    if write_tif:
        write_geotiff(os.path.join(out_dir, "pseudo_labels.tif"), lbl, scene, nodata=IGNORE)
        r8 = np.clip(R / (np.quantile(R[np.asarray(scene.valid)], 0.995) + 1e-6) * 255, 0, 255).astype(np.uint8)
        write_geotiff(os.path.join(out_dir, "response.tif"), r8, scene)
    return lbl
