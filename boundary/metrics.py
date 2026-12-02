"""Evaluation of boundary predictions against (partial) labels.

Only labelled pixels count (255 = ignore). Two families of scores:

* pixel  - precision / recall / F1 / IoU of the thresholded mask on labelled pixels.
* line   - tolerance-based centre-line scores (as in road / building-outline benchmarks):
           completeness = fraction of reference skeleton within `tol_m` of a predicted line,
           correctness  = fraction of predicted skeleton within `tol_m` of a reference wall,
                          counted only where the prediction lies on labelled pixels,
           quality      = harmonic mean of the two (reported as line_f1).
           Line scores do not punish a 1-2 pixel offset in wall width, which pixel scores do.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

IGNORE = 255


def evaluate(prob: np.ndarray, lbl: np.ndarray, gsd: float, region: np.ndarray | None = None,
             thresholds=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8), tol_m: float = 0.5) -> dict:
    known = lbl != IGNORE
    if region is not None:
        known &= region
    ref = (lbl == 1) & known
    if not known.any():
        return {}
    tol = max(1, int(round(tol_m / gsd)))
    ref_skel = skeletonize(ref)
    near_ref = ndi.binary_dilation(ref, iterations=tol)
    neg_known = (lbl == 0) & known
    rows = []
    for t in thresholds:
        pm = prob >= t
        tp = np.sum(pm & ref)
        fp = np.sum(pm & neg_known)
        fn = np.sum(~pm & ref)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        iou = tp / max(tp + fp + fn, 1)
        if region is not None:
            pm = pm & region
        ps = skeletonize(pm)
        near_pred = ndi.binary_dilation(pm, iterations=tol)
        comp = np.sum(ref_skel & near_pred) / max(ref_skel.sum(), 1)
        ps_known = ps & (known | near_ref)
        corr = np.sum(ps_known & near_ref) / max(ps_known.sum(), 1)
        lf1 = 2 * comp * corr / max(comp + corr, 1e-9)
        rows.append(dict(thr=t, precision=float(p), recall=float(r), f1=float(f1), iou=float(iou),
                         completeness=float(comp), correctness=float(corr), line_f1=float(lf1)))
    best = max(rows, key=lambda d: d["line_f1"] + d["f1"])
    return dict(best=best, sweep=rows)
