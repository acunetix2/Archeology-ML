"""Probability raster -> GIS vectors.

walls  : centre-line LineStrings. Hysteresis threshold -> skeleton -> graph (junction clusters and
         segments) -> spur pruning -> each segment traced into an ordered polyline that ends on
         the centroid of the junction it touches (so lines meet topologically) -> simplified.
fields : enclosed plots. Wall mask is closed across small gaps, then every connected background
         region that does not touch the mosaic edge / nodata is polygonised.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize, disk

from .raster import Scene, px_to_map

_N8 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
_OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _remove_small(mask, min_px):
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_px
    keep[0] = False
    return keep[lab]


def _neighbours(sk):
    return ndi.convolve(sk.astype(np.uint8), _N8, mode="constant") * sk


def prune_spurs(sk: np.ndarray, spur_px: int, rounds: int = 3) -> np.ndarray:
    """Remove terminal branches shorter than spur_px (end point -> junction)."""
    sk = sk.copy()
    for _ in range(rounds):
        nb = _neighbours(sk)
        junc = sk & (nb >= 3)
        jd = ndi.binary_dilation(junc, structure=np.ones((3, 3)))
        seg = sk & ~jd
        lab, n = ndi.label(seg, structure=np.ones((3, 3)))
        if n == 0:
            break
        sizes = ndi.sum_labels(seg, lab, np.arange(1, n + 1))
        ends = ndi.sum_labels(sk & (nb == 1), lab, np.arange(1, n + 1))
        touches_j = ndi.sum_labels(ndi.binary_dilation(jd) & seg, lab, np.arange(1, n + 1)) > 0
        kill = (sizes < spur_px) & (ends >= 1) & touches_j
        if not kill.any():
            break
        lut = np.zeros(n + 1, bool)
        lut[1:] = kill
        sk &= ~lut[lab]
        sk = skeletonize(sk)
    return sk


def _trace(coords_set, start):
    path = [start]
    coords_set.discard(start)
    cur = start
    while True:
        nxt = None
        for dy, dx in _OFFS:
            c = (cur[0] + dy, cur[1] + dx)
            if c in coords_set:
                nxt = c
                if dy == 0 or dx == 0:  # prefer 4-neighbours for a clean path
                    break
        if nxt is None:
            return path
        coords_set.discard(nxt)
        path.append(nxt)
        cur = nxt


def skeleton_to_lines(sk: np.ndarray, prob: np.ndarray):
    """Returns list of (N, 2) arrays of (row, col) float points and their mean probability."""
    nb = _neighbours(sk)
    junc = sk & (nb >= 3)
    jlab, nj = ndi.label(junc, structure=np.ones((3, 3)))
    jcent = np.array(ndi.center_of_mass(junc, jlab, np.arange(1, nj + 1))) if nj else np.zeros((0, 2))
    seg = sk & ~junc
    slab, ns = ndi.label(seg, structure=np.ones((3, 3)))
    objs = ndi.find_objects(slab)
    out = []
    H, W = sk.shape
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        sub = slab[sl] == i
        rr, cc = np.nonzero(sub)
        rr = rr + sl[0].start
        cc = cc + sl[1].start
        pts = set(zip(rr.tolist(), cc.tolist()))
        # endpoints: <= 1 neighbour within the segment
        start = None
        for p in pts:
            k = sum((p[0] + dy, p[1] + dx) in pts for dy, dx in _OFFS)
            if k <= 1:
                start = p
                break
        if start is None:
            start = next(iter(pts))
        path = _trace(set(pts), start)
        arr = np.array(path, float)
        # attach to adjacent junction clusters
        for end_i in (0, -1):
            y, x = int(arr[end_i][0]), int(arr[end_i][1])
            y0, y1, x0, x1 = max(0, y - 1), min(H, y + 2), max(0, x - 1), min(W, x + 2)
            js = np.unique(jlab[y0:y1, x0:x1])
            js = js[js > 0]
            if len(js):
                c = jcent[js[0] - 1]
                arr = np.vstack([c, arr]) if end_i == 0 else np.vstack([arr, c])
        if len(arr) < 2:
            continue
        mp = float(prob[rr, cc].mean())
        out.append((arr, mp))
    return out


def vectorize(prob: np.ndarray, scene: Scene, vcfg, thr: float | None = None, log=print):
    import geopandas as gpd
    from shapely.geometry import LineString

    gsd = scene.gsd
    hi = vcfg.threshold if thr is None else thr
    lo = min(vcfg.low_threshold, hi * 0.8)
    p = prob.astype(np.float32)
    mask = apply_hysteresis_threshold(p, lo, hi) & np.asarray(scene.valid)
    mask = ndi.binary_closing(mask, structure=disk(max(1, int(round(0.15 / gsd)))))
    mask = _remove_small(mask, max(4, int((vcfg.min_line_m * 0.3) / gsd ** 2)))
    sk = skeletonize(mask)
    sk = prune_spurs(sk, max(2, int(vcfg.spur_m / gsd)))
    lines = skeleton_to_lines(sk, p)
    recs = []
    for arr, mp in lines:
        xy = px_to_map(scene.transform, arr[:, ::-1])
        ls = LineString(xy)
        if ls.length < 1e-6:
            continue
        ls = ls.simplify(vcfg.simplify_m, preserve_topology=False)
        recs.append(dict(length_m=ls.length, mean_prob=mp, geometry=ls))
    walls = gpd.GeoDataFrame(recs, geometry="geometry", crs=scene.crs)
    if len(walls):
        # drop short isolated fragments (keep short pieces that join others: part of the network)
        sidx = walls.sindex
        keep = []
        for i, g in enumerate(walls.geometry):
            if g.length >= vcfg.min_line_m:
                keep.append(True)
                continue
            hits = [j for j in sidx.query(g.buffer(gsd * 2)) if j != i]
            keep.append(len(hits) >= 1 and g.length >= vcfg.spur_m)
        walls = walls[np.array(keep)].reset_index(drop=True)
    log(f"walls: {len(walls)} polylines, total {walls.length.sum() / 1000:.2f} km")
    fields = polygonize_fields(mask, scene, vcfg, log)
    return walls, fields, mask


def polygonize_fields(mask: np.ndarray, scene: Scene, vcfg, log=print):
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import shape

    gsd = scene.gsd
    valid = np.asarray(scene.valid)
    r = max(1, int(round(vcfg.close_gap_m / 2 / gsd)))
    closed = ndi.binary_dilation(mask, structure=disk(r))
    space = valid & ~closed
    lab, n = ndi.label(space)
    # regions touching nodata or the image border are not enclosed fields
    edge = ~valid | np.pad(np.zeros((mask.shape[0] - 2, mask.shape[1] - 2), bool), 1, constant_values=True)
    bad = np.unique(lab[ndi.binary_dilation(edge, iterations=1) & (lab > 0)])
    lut = np.ones(n + 1, bool)
    lut[0] = False
    lut[bad] = False
    keep = lut[lab]
    # give back the dilation so polygons reach the wall centre-lines
    lab = np.where(keep, lab, 0).astype(np.int32)
    grown = ndi.grey_dilation(lab, footprint=disk(r)) * (lab == 0) * valid + lab
    recs = []
    for geom, v in shapes(grown.astype(np.int32), mask=grown > 0, transform=scene.transform, connectivity=4):
        g = shape(geom)
        if g.area >= vcfg.min_field_m2:
            g = g.simplify(vcfg.simplify_m)
            recs.append(dict(field_id=int(v), area_m2=g.area, perimeter_m=g.length, geometry=g))
    fields = gpd.GeoDataFrame(recs, geometry="geometry", crs=scene.crs)
    if len(fields):
        fields = fields.dissolve("field_id", as_index=False)
        fields["area_m2"] = fields.area
        fields["perimeter_m"] = fields.length
    log(f"fields: {len(fields)} enclosed plots")
    return fields
