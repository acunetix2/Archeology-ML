"""Check on a run while it trains, without disturbing it.

status    : stage, latest iteration / loss / speed / ETA, validation history and best checkpoint.
quicklook : run the newest checkpoint (last.pt) on a few fixed sample spots and write
            side-by-side images (mosaic | prediction | pseudo-label) to <work_dir>/quicklook/.
            Cheap (a few tiles, no TTA), so it is safe to run while training.
"""
from __future__ import annotations

import glob
import json
import os
import re

import cv2
import numpy as np


def _models(cfg):
    return sorted(glob.glob(os.path.join(cfg.work_dir, "models", "round*")),
                  key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))


def status(cfg):
    log = os.path.join(cfg.work_dir, "log.txt")
    if not os.path.exists(log):
        print(f"no log at {log} - has the run started?")
        return
    lines = open(log, encoding="utf-8").read().splitlines()
    starts = [i for i, l in enumerate(lines) if "] == " in l]
    lines = lines[starts[-1]:] if starts else lines
    print(lines[0])
    print(f"now    : {lines[-1]}")
    it = [l for l in lines if re.search(r"\] it +\d+/", l)]
    if it:
        last = it[-1]
        m = re.search(r"it +(\d+)/(\d+).*?([\d.]+)s/it", last)
        step, total, spi = int(m.group(1)), int(m.group(2)), float(m.group(3))
        print(f"latest : {last.split('] ', 1)[1]}")
        print(f"stage  : {_stage(lines)} - {step}/{total} iterations, "
              f"~{(total - step) * spi / 60:.0f} min left in this stage")
    for d in _models(cfg):
        h = os.path.join(d, "history.json")
        if not os.path.exists(h):
            continue
        print(f"\n{os.path.basename(d)} validation (held-out strip):")
        print("  step   thr   pixP   pixR  pixF1 | complete correct lineF1")
        for r in json.load(open(h)):
            b = r["val"].get("best", {})
            if b:
                print(f"  {r['step']:5d}  {b['thr']:.1f}  {b['precision']:.3f}  {b['recall']:.3f}  {b['f1']:.3f} |"
                      f"   {b['completeness']:.3f}   {b['correctness']:.3f}  {b['line_f1']:.3f}")
        bj = os.path.join(d, "best.json")
        if os.path.exists(bj):
            print(f"  finished; best checkpoint at step {json.load(open(bj)).get('step')}")
    errs = [l for l in lines if "Traceback" in l or "Error" in l]
    if errs:
        print("\nERRORS in log:\n  " + "\n  ".join(errs[-5:]))
    s = os.path.join(cfg.work_dir, "predictions", "summary.json")
    if os.path.exists(s):
        print("\nfinal prediction:", json.dumps(json.load(open(s)), indent=1))


def _stage(lines):
    st = "training round 0"
    for l in lines:
        if "initialised from" in l:
            st = "training student round " + re.findall(r"round(\d+)", l)[0] + "+1"
        if "round" in l and "labels:" in l:
            st = "training " + l.split("] ", 1)[1].split(" labels")[0]
    return st


def quicklook(cfg, ckpt=None, n=3, size_m=60.0, device="cpu", log=print):
    import torch
    from .infer import predict_scene
    from .pipeline import labels_path, scene_of
    from .raster import Scene
    from .train import load_model

    if ckpt is None:
        cands = [os.path.join(d, f) for d in _models(cfg)[::-1] for f in ("last.pt", "best.pt")]
        cands = [c for c in cands if os.path.exists(c)]
        if not cands:
            print("no checkpoint yet - the first one is written at the first validation "
                  f"(iteration {cfg.train.val_every})")
            return
        ckpt = cands[0]
    torch.set_num_threads(2)   # leave cores for the training process
    model, ck = load_model(ckpt, device)
    scene = scene_of(cfg, log=lambda m: None)
    lp = labels_path(cfg, 0)
    lbl = np.load(lp, mmap_mode="r") if os.path.exists(lp) else None
    H, W = scene.shape
    half = int(size_m / scene.gsd / 2)
    valid = np.asarray(scene.valid)
    # fixed, reproducible spots spread over the mosaic (valid pixels only)
    rr, cc = np.nonzero(valid[::64, ::64])
    order = np.argsort(cc)
    pick = [order[int(k)] for k in np.linspace(len(order) * 0.15, len(order) * 0.85, n)]
    out_dir = os.path.join(cfg.work_dir, "quicklook")
    os.makedirs(out_dir, exist_ok=True)
    tag = os.path.basename(os.path.dirname(ckpt)) + f"_step{ck.get('step', 'x')}"
    paths = []
    for k, i in enumerate(pick):
        cy = int(np.clip(rr[i] * 64, half, H - half))
        cx = int(np.clip(cc[i] * 64, half, W - half))
        sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
        sub = Scene(np.ascontiguousarray(scene.rgb[sl]), np.ascontiguousarray(scene.valid[sl]),
                    scene.transform, scene.crs, scene.level)
        prob, _ = predict_scene(model, sub, tile=min(1024, 2 * half // 32 * 32), overlap=64, tta=False,
                                batch=1, device=device, log=None)
        rgb = np.asarray(sub.rgb).astype(np.float32)
        p = prob.astype(np.float32)[..., None]
        pred = rgb * (1 - 0.85 * p) + np.array([255, 30, 30]) * 0.85 * p
        panels = [rgb, pred]
        if lbl is not None:
            l = np.asarray(lbl[sl])
            ov = rgb.copy()
            ov[l == 1] = [255, 30, 30]
            ov[l == 255] = ov[l == 255] * 0.6 + np.array([0, 0, 255]) * 0.4
            panels.append(ov)
        img = np.concatenate([np.pad(x, ((0, 0), (0, 6), (0, 0)), constant_values=255) for x in panels], 1)
        img = cv2.resize(img.clip(0, 255).astype(np.uint8), None, fx=900 / img.shape[0], fy=900 / img.shape[0],
                         interpolation=cv2.INTER_AREA)
        path = os.path.join(out_dir, f"{tag}_spot{k + 1}.jpg")
        cv2.imwrite(path, img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(path)
    print(f"checkpoint {ckpt} (step {ck.get('step')})")
    print("panels: mosaic | model prediction (red = wall probability) | pseudo-label (red wall, blue ignored)")
    for p in paths:
        print("  " + os.path.abspath(p))
