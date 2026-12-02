"""Shared helpers: tiled reading, oriented-box geometry, duplicate suppression and F1 matching."""
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree
from shapely.prepared import prep

SRC = "settlement_drone.tif"
FACTOR = 2            # work at the x2 overview: 4.76 cm pixels
TILE_PX = 1024
CRS = 32737
import os
SUBMIT = os.environ.get("SUBMIT_DIR", "submission")   # dry runs point this at a scratch folder


def open_src():
    return rasterio.open(SRC)


def read_tile(ds, col, row, size=TILE_PX, factor=FACTOR):
    """Read a size x size tile whose top-left is (col, row) on the x`factor` grid. Returns (rgb, transform)."""
    win = Window(col * factor, row * factor, size * factor, size * factor)
    img = ds.read(window=win, out_shape=(3, size, size), resampling=Resampling.average, boundless=True, fill_value=0)
    tr = ds.window_transform(win) * rasterio.Affine.scale(factor)
    return np.ascontiguousarray(np.moveaxis(img, 0, -1)), tr


def px_to_map(tr, pts):
    """pts: (N, 2) pixel (x=col, y=row) -> (N, 2) map coordinates."""
    pts = np.asarray(pts, float)
    return np.c_[tr.c + pts[:, 0] * tr.a, tr.f + pts[:, 1] * tr.e]


def rect_metrics(poly):
    """Oriented-box measurements of a (rotated) rectangle in a metric CRS.
    Returns area_m2, length_m (long side), width_m, orientation_deg (bearing of the long side,
    0-180 clockwise from grid north)."""
    r = poly.minimum_rotated_rectangle
    c = np.asarray(r.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    l1, l2 = np.hypot(*e1), np.hypot(*e2)
    long = e1 if l1 >= l2 else e2
    bearing = (np.degrees(np.arctan2(long[0], long[1])) + 360.0) % 180.0
    return r.area, max(l1, l2), min(l1, l2), bearing


def dedup(gdf, iou_thr=0.3, iomin_thr=0.6, score="confidence", priority=None):
    """Greedy duplicate suppression on polygons.
    Boxes are visited best-first (by `priority` columns, then score). A box is dropped if a kept box
    overlaps it with IoU > iou_thr, or covers more than iomin_thr of the smaller box (catches a
    truncated half-roof from a tile edge that sits inside the full detection)."""
    order_cols = (priority or []) + [score]
    g = gdf.sort_values(order_cols, ascending=False).reset_index(drop=True)
    geoms = list(g.geometry)
    areas = np.array([x.area for x in geoms])
    tree = STRtree(geoms)
    keep = np.zeros(len(g), bool)
    removed = np.zeros(len(g), bool)
    for i, gi in enumerate(geoms):
        if removed[i]:
            continue
        keep[i] = True
        for j in tree.query(gi):
            if j <= i or removed[j]:
                continue
            inter = gi.intersection(geoms[j]).area
            if inter <= 0:
                continue
            iou = inter / (areas[i] + areas[j] - inter)
            iomin = inter / min(areas[i], areas[j])
            if iou > iou_thr or iomin > iomin_thr:
                removed[j] = True
    return g[keep].reset_index(drop=True)


def match_f1(pred, ref, iou_thr=0.3):
    """One-to-one greedy matching (highest IoU first). Returns dict with tp, fp, fn, precision,
    recall, f1, and the index sets of matched reference/prediction features."""
    pg, rg = list(pred.geometry), list(ref.geometry)
    pairs = []
    if len(pg) and len(rg):
        tree = STRtree(rg)
        for i, p in enumerate(pg):
            for j in tree.query(p):
                inter = p.intersection(rg[j]).area
                if inter > 0:
                    iou = inter / (p.area + rg[j].area - inter)
                    if iou >= iou_thr:
                        pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    mp, mr = set(), set()
    for iou, i, j in pairs:
        if i not in mp and j not in mr:
            mp.add(i); mr.add(j)
    tp = len(mp); fp = len(pg) - tp; fn = len(rg) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1, matched_ref=mr, matched_pred=mp)


def missed_neighbours(ref, matched_ref, touch_m=0.3):
    """Reference structures that were missed while touching (within touch_m) a detected one."""
    rg = list(ref.geometry)
    det = [rg[j] for j in matched_ref]
    if not det:
        return 0
    tree = STRtree(det)
    n = 0
    for j, g in enumerate(rg):
        if j in matched_ref:
            continue
        if len(tree.query(g.buffer(touch_m), predicate="intersects")):
            n += 1
    return n


def footprint():
    return gpd.read_file("data/footprint.geojson").geometry.iloc[0]
