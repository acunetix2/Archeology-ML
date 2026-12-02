"""End-to-end orchestration: prepare -> train -> self-train rounds -> predict -> vectorize."""
from __future__ import annotations

import json
import os
import time

import cv2
import numpy as np

from .data import fuse_manual_labels
from .infer import predict_scene
from .pseudolabel import IGNORE, build_pseudo_labels
from .raster import load_scene, write_geotiff
from .train import load_model, pick_device, train
from .vectorize import vectorize


class Logger:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def _p(cfg, *a):
    return os.path.join(cfg.work_dir, *a)


def scene_of(cfg, log=print):
    return load_scene(cfg.raster, cfg.work_dir, level=cfg.level, log=log)


def labels_path(cfg, r):
    return _p(cfg, "labels", f"round{r}.npy")


# ------------------------------------------------------------------ stages
def prepare(cfg, log=print):
    scene = scene_of(cfg, log)
    log(f"scene {scene.shape[1]} x {scene.shape[0]} px, GSD {scene.gsd * 100:.2f} cm, "
        f"valid {np.asarray(scene.valid).mean() * 100:.1f}%")
    lbl = build_pseudo_labels(scene, cfg, _p(cfg, "pseudo"), log=log)
    if cfg.get("manual_labels"):
        lbl = fuse_manual_labels(lbl, scene, cfg.manual_labels, cfg.manual_line_width_m,
                                 cfg.get("manual_aoi"), cfg.pseudo.ignore_band_m)
        log(f"fused manual labels from {cfg.manual_labels}")
    os.makedirs(_p(cfg, "labels"), exist_ok=True)
    np.save(labels_path(cfg, 0), lbl)
    return scene, lbl


def train_round(cfg, r, log=print, device=None):
    scene = scene_of(cfg, log)
    lbl = np.load(labels_path(cfg, r), mmap_mode="r")
    eval_lbl = np.load(labels_path(cfg, 0), mmap_mode="r")
    init = None
    iters = cfg.train.iters
    if r > 0:
        init = _p(cfg, "models", f"round{r - 1}", "best.pt")
        iters = max(1, int(cfg.train.iters * cfg.selftrain.get("iters_frac", 0.5)))
    lbl = np.ascontiguousarray(lbl)
    return train(cfg, scene, lbl, _p(cfg, "models", f"round{r}"), init_ckpt=init, iters=iters,
                 eval_labels=np.ascontiguousarray(eval_lbl), log=log, device=device)


def relabel(cfg, r, log=print, device=None):
    """Teacher (round r) predicts everywhere; confident pixels become round r+1 labels."""
    device = pick_device(device)
    scene = scene_of(cfg, log)
    model, ck = load_model(_p(cfg, "models", f"round{r}", "best.pt"), device)
    prob, _ = predict_scene(model, scene, cfg.infer.tile, cfg.infer.overlap, cfg.infer.tta,
                            cfg.infer.batch, device, amp=bool(cfg.train.amp), log=log)
    prob = prob.astype(np.float32)
    base = np.load(labels_path(cfg, 0))
    S = cfg.selftrain
    valid = np.asarray(scene.valid)
    new = np.full(base.shape, IGNORE, np.uint8)
    new[valid & (prob <= S.lo)] = 0
    pos = valid & (prob >= S.hi)
    if S.get("agree_with_pseudo"):
        from scipy import ndimage as ndi
        resp = np.load(_p(cfg, "pseudo", "response.npy")).astype(np.float32)
        cand = resp >= np.quantile(resp[valid], cfg.pseudo.neg_quantile)
        pos &= ndi.binary_dilation(cand, iterations=2)
    new[pos] = 1
    new[(base == 1) & (prob >= 0.5)] = 1          # confirmed pseudo positives stay positive
    if cfg.get("manual_labels"):                  # human labels always win
        man = fuse_manual_labels(np.full(base.shape, IGNORE, np.uint8), scene, cfg.manual_labels,
                                 cfg.manual_line_width_m, cfg.get("manual_aoi"), cfg.pseudo.ignore_band_m)
        new[man != IGNORE] = man[man != IGNORE]
    np.save(labels_path(cfg, r + 1), new)
    v = new[valid]
    log(f"round {r + 1} labels: pos {np.mean(v == 1):.3f} neg {np.mean(v == 0):.3f} "
        f"ignore {np.mean(v == IGNORE):.3f}")


def predict(ckpt, raster, out_dir, cfg, log=print, device=None, thr=None, tta=None):
    """Run a trained model on any orthomosaic (resampled to the model's training GSD)."""
    device = pick_device(device)
    os.makedirs(out_dir, exist_ok=True)
    model, ck = load_model(ckpt, device)
    scene = load_scene(raster, cfg.work_dir, gsd=ck["gsd"], log=log) if raster != cfg.raster \
        else scene_of(cfg, log)
    tta = cfg.infer.tta if tta is None else tta
    t0 = time.time()
    prob, dist = predict_scene(model, scene, cfg.infer.tile, cfg.infer.overlap, tta, cfg.infer.batch,
                               device, amp=bool(cfg.train.amp), log=log)
    log(f"inference {time.time() - t0:.0f}s")
    p8 = (prob.astype(np.float32) * 255).round().astype(np.uint8)
    write_geotiff(os.path.join(out_dir, "boundary_prob.tif"), p8, scene)
    thr = thr if thr is not None else ck.get("thr", cfg.vector.threshold)
    walls, fields, mask = vectorize(prob, scene, cfg.vector, thr=thr, log=log)
    write_geotiff(os.path.join(out_dir, "boundary_mask.tif"), mask.astype(np.uint8), scene, nodata=0)
    gpkg = os.path.join(out_dir, "boundaries.gpkg")
    if os.path.exists(gpkg):
        os.remove(gpkg)
    if len(walls):
        walls.to_file(gpkg, layer="walls", driver="GPKG")
    if len(fields):
        fields.to_file(gpkg, layer="fields", driver="GPKG")
    _preview(scene, prob, os.path.join(out_dir, "preview.jpg"))
    summary = dict(raster=raster, ckpt=ckpt, gsd_m=scene.gsd, threshold=thr, tta=tta,
                   walls=len(walls), wall_km=float(walls.length.sum() / 1000) if len(walls) else 0,
                   fields=len(fields), median_field_m2=float(fields.area.median()) if len(fields) else 0,
                   val=ck.get("val"))
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    log(json.dumps(summary))
    return summary


def _preview(scene, prob, path, max_side=4000):
    H, W = scene.shape
    f = max(1, int(np.ceil(max(H, W) / max_side)))
    rgb = np.asarray(scene.rgb[::f, ::f]).astype(np.float32)
    p = prob[::f, ::f].astype(np.float32)[..., None]
    red = np.array([255, 30, 30], np.float32)
    ov = rgb * (1 - 0.85 * p) + red * 0.85 * p
    cv2.imwrite(path, ov.clip(0, 255).astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])


def run_all(cfg, log=print, device=None, skip_prepare=False):
    if not (skip_prepare and os.path.exists(labels_path(cfg, 0))):
        prepare(cfg, log)
    rounds = int(cfg.selftrain.rounds)
    results = {}
    for r in range(rounds + 1):
        if r > 0:
            relabel(cfg, r - 1, log, device)
        _, best = train_round(cfg, r, log, device)
        results[f"round{r}"] = best
    final = _p(cfg, "models", f"round{rounds}", "best.pt")
    summary = predict(final, cfg.raster, _p(cfg, "predictions"), cfg, log, device)
    results["final"] = summary
    json.dump(results, open(_p(cfg, "results.json"), "w"), indent=1, default=str)
    return results
