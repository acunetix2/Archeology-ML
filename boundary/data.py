"""Training data: spatial split, manual-label fusion, and an augmented random-crop dataset."""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset

from .pseudolabel import IGNORE
from .raster import Scene

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ------------------------------------------------------------------ spatial split
def split_masks(scene: Scene, n_blocks: int, val_block: int, gap_m: float):
    """Cut the valid area into `n_blocks` vertical strips of equal valid area; one is validation.
    A `gap_m` buffer either side of the validation strip belongs to neither set, so training
    crops never see validation pixels. Returns (train_cols, val_cols) boolean column masks."""
    valid = np.asarray(scene.valid)
    colsum = valid.sum(0).astype(np.float64)
    cum = np.cumsum(colsum) / colsum.sum()
    edges = [int(np.searchsorted(cum, k / n_blocks)) for k in range(n_blocks + 1)]
    edges[-1] = valid.shape[1]
    c0, c1 = edges[val_block], edges[val_block + 1]
    gap = int(math.ceil(gap_m / scene.gsd))
    W = valid.shape[1]
    val_cols = np.zeros(W, bool)
    val_cols[c0:c1] = True
    train_cols = np.ones(W, bool)
    train_cols[max(0, c0 - gap):min(W, c1 + gap)] = False
    return train_cols, val_cols


# ------------------------------------------------------------------ manual labels
def fuse_manual_labels(lbl: np.ndarray, scene: Scene, lines_path: str, width_m: float,
                       aoi_path: str | None = None, ignore_band_m: float = 0.3) -> np.ndarray:
    """Burn digitised wall lines (any line/polygon layer) into the label image as positives.
    Inside `aoi_path` polygons the digitisation is taken as complete: everything else becomes
    background (with an ignore band around each line). Outside the AOI, pseudo-labels remain."""
    import geopandas as gpd
    from rasterio.features import rasterize

    out = lbl.copy()
    H, W = lbl.shape
    lines = gpd.read_file(lines_path).to_crs(scene.crs)
    geoms = [g.buffer(width_m / 2) for g in lines.geometry if g is not None and not g.is_empty]
    pos = rasterize([(g, 1) for g in geoms], out_shape=(H, W), transform=scene.transform,
                    fill=0, dtype=np.uint8).astype(bool)
    if aoi_path:
        aoi = gpd.read_file(aoi_path).to_crs(scene.crs)
        inside = rasterize([(g, 1) for g in aoi.geometry], out_shape=(H, W), transform=scene.transform,
                           fill=0, dtype=np.uint8).astype(bool) & np.asarray(scene.valid)
        band = ndi.binary_dilation(pos, iterations=max(1, int(ignore_band_m / scene.gsd)))
        out[inside] = 0
        out[inside & band] = IGNORE
    out[pos] = 1
    return out


# ------------------------------------------------------------------ augmentation helpers
def _color_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """img float32 0..1 RGB. Brightness / contrast / saturation / hue / gamma, illumination
    gradients and sensor noise - UAV mosaics differ mostly in these between flights."""
    if rng.random() < 0.8:
        img = img * rng.uniform(0.75, 1.25) + rng.uniform(-0.08, 0.08)
        m = img.mean()
        img = (img - m) * rng.uniform(0.7, 1.35) + m
    if rng.random() < 0.5:
        g = img.mean(-1, keepdims=True)
        img = g + (img - g) * rng.uniform(0.5, 1.5)
    if rng.random() < 0.3:
        hsv = cv2.cvtColor(np.clip(img, 0, 1), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-12, 12)) % 360
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if rng.random() < 0.3:
        img = np.clip(img, 0, 1) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.3:  # linear illumination gradient (vignetting, cloud shadow edge)
        h, w = img.shape[:2]
        th = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ramp = (np.cos(th) * xx / w + np.sin(th) * yy / h)
        img = img * (1 + rng.uniform(-0.25, 0.25) * (ramp - ramp.mean()))[..., None]
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.25:
        img = img + rng.normal(0, rng.uniform(0.005, 0.03), img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32)


def dist_target(pos: np.ndarray, gsd: float, dmax_m: float = 1.0) -> np.ndarray:
    """1 on a wall, decaying linearly to 0 at dmax_m from the nearest wall pixel."""
    if not pos.any():
        return np.zeros(pos.shape, np.float32)
    d = ndi.distance_transform_edt(~pos) * gsd
    return np.clip(1 - d / dmax_m, 0, 1).astype(np.float32)


def normalize(img01: np.ndarray) -> np.ndarray:
    return (img01 - MEAN) / STD


# ------------------------------------------------------------------ dataset
class CropDataset(Dataset):
    """Random crops (with geometric + photometric augmentation) from a cached scene.

    Half of the crops are centred on a known boundary pixel so the rare class is seen often; the
    rest are uniform over valid area (where most hard negatives live). Pixels outside the allowed
    columns (the validation strip + gap) are set to ignore."""

    def __init__(self, scene: Scene, labels: np.ndarray, allowed_cols: np.ndarray, crop: int,
                 length: int, seed: int = 0, augment: bool = True, pos_frac: float = 0.5,
                 scale_range=(0.75, 1.33)):
        self.s, self.lbl, self.crop, self.length = scene, labels, crop, length
        self.allowed = allowed_cols
        self.augment, self.pos_frac, self.scale_range = augment, pos_frac, scale_range
        self.seed = seed
        H, W = scene.shape
        valid = np.asarray(scene.valid)
        rr, cc = np.nonzero(valid[::8, ::8] & allowed_cols[None, ::8])
        self.any_pts = np.c_[rr * 8, cc * 8]
        pr, pc = np.nonzero((labels[::4, ::4] == 1) & allowed_cols[None, ::4])
        self.pos_pts = np.c_[pr * 4, pc * 4] if len(pr) else self.any_pts
        self.epoch = 0

    def __len__(self):
        return self.length

    def _read(self, cy, cx, size):
        H, W = self.s.shape
        y0, x0 = cy - size // 2, cx - size // 2
        ys, xs = slice(max(0, y0), min(H, y0 + size)), slice(max(0, x0), min(W, x0 + size))
        img = np.zeros((size, size, 3), np.uint8)
        lab = np.full((size, size), IGNORE, np.uint8)
        dy, dx = ys.start - y0, xs.start - x0
        hh, ww = ys.stop - ys.start, xs.stop - xs.start
        img[dy:dy + hh, dx:dx + ww] = self.s.rgb[ys, xs]
        lab[dy:dy + hh, dx:dx + ww] = self.lbl[ys, xs]
        allowed = np.zeros(size, bool)
        allowed[dx:dx + ww] = self.allowed[xs]
        lab[:, ~allowed] = IGNORE
        return img, lab

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        pts = self.pos_pts if rng.random() < self.pos_frac else self.any_pts
        cy, cx = pts[rng.integers(len(pts))] + rng.integers(-8, 9, 2)
        c = self.crop
        sc = rng.uniform(*self.scale_range) if self.augment else 1.0
        src = int(round(c * sc))
        if self.augment:  # read a larger window so rotation by an arbitrary angle has no corners
            src_r = int(math.ceil(src * 1.42))
            img, lab = self._read(int(cy), int(cx), src_r)
            ang = rng.uniform(0, 360)
            M = cv2.getRotationMatrix2D((src_r / 2, src_r / 2), ang, c / src)
            M[:, 2] += (c - src_r) / 2
            img = cv2.warpAffine(img, M, (c, c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            lab = cv2.warpAffine(lab, M, (c, c), flags=cv2.INTER_NEAREST, borderValue=IGNORE)
            if rng.random() < 0.5:
                img, lab = img[:, ::-1], lab[:, ::-1]
        else:
            img, lab = self._read(int(cy), int(cx), c)
        img = img.astype(np.float32) / 255.0
        if self.augment:
            img = _color_jitter(img, rng)
        gsd = self.s.gsd * (src / c)
        dist = dist_target(lab == 1, gsd)
        x = torch.from_numpy(np.ascontiguousarray(normalize(img).transpose(2, 0, 1)))
        return x, torch.from_numpy(np.ascontiguousarray(lab)), torch.from_numpy(dist)
