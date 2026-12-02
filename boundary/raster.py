"""Raster I/O: cached overview arrays, georeferencing and GeoTIFF writing."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window


@dataclass
class Scene:
    rgb: np.ndarray          # (H, W, 3) uint8, memory-mapped
    valid: np.ndarray        # (H, W) bool
    transform: rasterio.Affine
    crs: object
    level: float

    @property
    def gsd(self) -> float:
        return abs(self.transform.a)

    @property
    def shape(self):
        return self.rgb.shape[:2]

    def m2px(self, metres: float) -> float:
        return metres / self.gsd


def _cache_paths(work_dir, raster_path, tag):
    stem = os.path.splitext(os.path.basename(raster_path))[0].replace(" ", "_")
    base = os.path.join(work_dir, "cache", f"{stem}_{tag}")
    return base + "_rgb.npy", base + "_valid.npy", base + "_meta.json"


def load_scene(raster_path: str, work_dir: str, level: int | None = None, gsd: float | None = None,
               log=print) -> Scene:
    """Read an orthomosaic resampled by an integer overview `level` (decimation factor) or to an
    exact ground sample distance `gsd` (metres), caching the result to .npy files.

    `gsd` is what a deployed model uses: any new UAV mosaic is brought to the GSD the network was
    trained at. Reads go through GDAL overviews when present, in row strips to bound memory.
    """
    if (level is None) == (gsd is None):
        raise ValueError("give exactly one of level / gsd")
    tag = f"L{level}" if level is not None else f"g{gsd * 100:.2f}cm"
    os.makedirs(os.path.join(work_dir, "cache"), exist_ok=True)
    p_rgb, p_val, p_meta = _cache_paths(work_dir, raster_path, tag)
    if os.path.exists(p_meta):
        meta = json.load(open(p_meta))
        tr = rasterio.Affine(*meta["transform"])
        return Scene(np.load(p_rgb, mmap_mode="r"), np.load(p_val, mmap_mode="r"), tr,
                     rasterio.crs.CRS.from_wkt(meta["crs"]), meta["level"])

    with rasterio.open(raster_path) as ds:
        if ds.crs is None or not ds.crs.is_projected:
            raise ValueError(f"{raster_path}: needs a projected (metric) CRS, got {ds.crs}")
        fac = float(level) if level is not None else gsd / abs(ds.res[0])
        H, W = int(round(ds.height / fac)), int(round(ds.width / fac))
        log(f"caching {os.path.basename(raster_path)}: {W} x {H} px at {abs(ds.res[0]) * fac * 100:.2f} cm")
        rgb = np.lib.format.open_memmap(p_rgb + ".tmp", mode="w+", dtype=np.uint8, shape=(H, W, 3))
        valid = np.zeros((H, W), bool)
        strip = 1024
        sy = ds.height / H
        for r0 in range(0, H, strip):
            h = min(strip, H - r0)
            y0, y1 = int(round(r0 * sy)), min(ds.height, int(round((r0 + h) * sy)))
            win = Window(0, y0, ds.width, y1 - y0)
            a = ds.read(window=win, out_shape=(ds.count, h, W), resampling=Resampling.average)
            if a.dtype != np.uint8:  # e.g. 16-bit mosaics: robust stretch to 8 bit
                hi = np.percentile(a[:3], 99.5) or 1
                a = np.clip(a.astype(np.float32) / hi * 255, 0, 255).astype(np.uint8)
            rgb[r0:r0 + h] = np.moveaxis(a[:3], 0, -1)
            if ds.count >= 4:
                valid[r0:r0 + h] = a[3] > 127
            elif ds.nodata is not None:
                valid[r0:r0 + h] = (a[:3] != ds.nodata).any(0)
            else:
                valid[r0:r0 + h] = a[:3].max(0) > 0
        tr = ds.transform * rasterio.Affine.scale(ds.width / W, ds.height / H)
        crs = ds.crs
    rgb.flush()
    del rgb
    os.replace(p_rgb + ".tmp", p_rgb)
    np.save(p_val, valid)
    json.dump(dict(transform=list(tr)[:6], crs=crs.to_wkt(), level=fac), open(p_meta, "w"))
    return load_scene(raster_path, work_dir, level=level, gsd=gsd, log=log)


def write_geotiff(path: str, arr: np.ndarray, scene: Scene, nodata=None, compress="deflate"):
    """Write a single-band (H, W) or multi-band (C, H, W) array georeferenced to `scene`."""
    if arr.ndim == 2:
        arr = arr[None]
    prof = dict(driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                dtype=arr.dtype, crs=scene.crs, transform=scene.transform, tiled=True,
                blockxsize=256, blockysize=256, compress=compress, nodata=nodata, BIGTIFF="IF_SAFER")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr)


def px_to_map(transform, xy: np.ndarray) -> np.ndarray:
    """(N, 2) pixel (col, row) -> (N, 2) map coords, pixel centres."""
    xy = np.asarray(xy, float) + 0.5
    return np.c_[transform.c + xy[:, 0] * transform.a + xy[:, 1] * transform.b,
                 transform.f + xy[:, 0] * transform.d + xy[:, 1] * transform.e]
