"""Tiled inference over a region of the orthomosaic, with duplicate removal across tile seams.

Tiling: TILE_PX x TILE_PX tiles at 4.76 cm (48.7 m), stride TILE_PX - OVERLAP_PX. The overlap
(OVERLAP_PX = 320 px = 15.2 m) is larger than almost every roof in the settlement, so every roof
lies wholly inside at least one tile.

Duplicates: every detection is tagged `truncated` if it touches an internal tile edge (within
EDGE_PX). Boxes are then visited best-first - complete boxes before truncated ones, higher
confidence first - and a box is dropped if a kept box overlaps it with IoU > 0.3, or covers > 60 %
of the smaller of the two (a truncated half-roof inside the complete detection).
"""
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, box
from shapely.prepared import prep
from common import open_src, read_tile, px_to_map, dedup, footprint, TILE_PX, FACTOR, CRS

OVERLAP_PX = 320
EDGE_PX = 4
BATCH = 8


def tile_grid(ds, region, tile=TILE_PX, overlap=OVERLAP_PX):
    """Top-left (col, row) on the x2 grid of tiles that intersect `region` (a polygon, EPSG:32737)."""
    res = ds.res[0] * FACTOR
    W, H = ds.width // FACTOR, ds.height // FACTOR
    stride = tile - overlap
    minx, miny, maxx, maxy = region.bounds
    c0 = max(0, int((minx - ds.bounds.left) / res) - overlap)
    c1 = min(W, int((maxx - ds.bounds.left) / res) + 1)
    r0 = max(0, int((ds.bounds.top - maxy) / res) - overlap)
    r1 = min(H, int((ds.bounds.top - miny) / res) + 1)
    cols = list(range(c0, max(c0 + 1, c1 - tile + stride), stride))
    rows = list(range(r0, max(r0 + 1, r1 - tile + stride), stride))
    rp = prep(region)
    out = []
    for r in rows:
        for c in cols:
            x0 = ds.bounds.left + c * res
            y0 = ds.bounds.top - r * res
            if rp.intersects(box(x0, y0 - tile * res, x0 + tile * res, y0)):
                out.append((c, r))
    return out, (cols[0], rows[0], cols[-1], rows[-1])


def detect_region(model_path, region=None, conf=0.05, task="obb", iou_nms=0.5, log=print,
                  overlap=OVERLAP_PX, dedup_iou=0.3, dedup_iomin=0.6):
    from ultralytics import YOLO
    model = YOLO(model_path)
    ds = open_src()
    fp = footprint()
    region = fp if region is None else region.intersection(fp)
    tiles, (cmin, rmin, cmax, rmax) = tile_grid(ds, region, overlap=overlap)
    log(f"{len(tiles)} tiles of {TILE_PX}px, overlap {overlap}px")
    recs = []
    t0 = time.time()
    for b in range(0, len(tiles), BATCH):
        chunk = tiles[b:b + BATCH]
        imgs, trs = [], []
        for c, r in chunk:
            rgb, tr = read_tile(ds, c, r)
            imgs.append(rgb[:, :, ::-1].copy())   # ultralytics wants BGR arrays
            trs.append(tr)
        res = model.predict(imgs, imgsz=TILE_PX, conf=conf, iou=iou_nms, max_det=1500, verbose=False)
        for (c, r), tr, out in zip(chunk, trs, res):
            # internal edges only: a box touching the outer edge of the grid is not a seam artefact
            edges = dict(l=c > cmin, t=r > rmin, r=c < cmax, b=r < rmax)
            if task == "obb":
                if out.obb is None or len(out.obb) == 0:
                    continue
                corners = out.obb.xyxyxyxy.cpu().numpy()
                confs = out.obb.conf.cpu().numpy()
            else:
                if out.boxes is None or len(out.boxes) == 0:
                    continue
                xy = out.boxes.xyxy.cpu().numpy()
                corners = np.stack([xy[:, [0, 1]], xy[:, [2, 1]], xy[:, [2, 3]], xy[:, [0, 3]]], axis=1)
                confs = out.boxes.conf.cpu().numpy()
            for pts, cf in zip(corners, confs):
                trunc = ((edges["l"] and pts[:, 0].min() < EDGE_PX) or (edges["t"] and pts[:, 1].min() < EDGE_PX) or
                         (edges["r"] and pts[:, 0].max() > TILE_PX - EDGE_PX) or
                         (edges["b"] and pts[:, 1].max() > TILE_PX - EDGE_PX))
                poly = Polygon(px_to_map(tr, pts))
                if poly.is_valid and poly.area > 0.3:
                    recs.append(dict(confidence=float(cf), truncated=bool(trunc), complete=not trunc,
                                     tile=f"{c}_{r}", geometry=poly))
        if (b // BATCH) % 25 == 0:
            el = time.time() - t0
            log(f"  {min(b + BATCH, len(tiles))}/{len(tiles)} tiles, {len(recs)} raw boxes, {el:.0f}s elapsed")
    raw = gpd.GeoDataFrame(recs, geometry="geometry", crs=CRS) if recs else gpd.GeoDataFrame(
        columns=["confidence", "truncated", "complete", "tile", "geometry"], geometry="geometry", crs=CRS)
    if len(raw) == 0:
        return raw, raw, dict(tiles=len(tiles), raw=0, kept=0)
    kept = dedup(raw, iou_thr=dedup_iou, iomin_thr=dedup_iomin, priority=["complete"])
    rp = prep(region)
    kept = kept[[rp.contains(g.centroid) for g in kept.geometry]].reset_index(drop=True)
    stats = dict(tiles=len(tiles), raw=len(raw), kept=len(kept), seconds=round(time.time() - t0))
    log(f"raw {len(raw)} -> {len(kept)} after duplicate removal and clip to region")
    return raw, kept, stats
