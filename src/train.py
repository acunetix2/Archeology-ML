"""Train a detector on the Level 1 labels (L2 oriented boxes, and L5's axis-aligned twin).

Usage:  python src/train.py --task obb|detect --zip submission/L1/L1_labels.zip --name obb [--epochs 80]

Fairness for L5: both detectors use the same tiles, the same train/validation split, the same
YOLO26-nano backbone size, image size, epochs, augmentation and seed. The only difference is the
box type: the axis-aligned labels are the upright envelope of each oriented label.

After training, the confidence threshold is chosen on the held-out validation tiles as the value
that maximises F1 (IoU >= 0.3, the judges' matching rule). Validation tiles are every 5th tile in
L1 tile order; the tiles were spread over the image, so the validation set is too.
"""
import argparse, json, os, shutil, zipfile
import numpy as np
import geopandas as gpd
from shapely.geometry import Polygon, box
from common import match_f1, TILE_PX

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["obb", "detect"], default="obb")
ap.add_argument("--zip", default="submission/L1/L1_labels.zip")
ap.add_argument("--name", default=None)
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--model", default=None, help="model size, e.g. n or s")
ap.add_argument("--device", default=None)
ap.add_argument("--val-every", type=int, default=5)
a = ap.parse_args()
size = a.model or "n"
weights = f"models/yolo26{size}-obb.pt" if a.task == "obb" else f"models/yolo26{size}.pt"
name = a.name or a.task
root = os.path.abspath(f"data/yolo_{name}")

# ---------------------------------------------------------------- dataset
shutil.rmtree(root, ignore_errors=True)
z = zipfile.ZipFile(a.zip)
tiles = sorted(n[7:-4] for n in z.namelist() if n.startswith("images/") and n.endswith(".jpg"))
val = set(tiles[::a.val_every])
for split in ("train", "val"):
    os.makedirs(f"{root}/images/{split}", exist_ok=True)
    os.makedirs(f"{root}/labels/{split}", exist_ok=True)
for t in tiles:
    split = "val" if t in val else "train"
    with open(f"{root}/images/{split}/{t}.jpg", "wb") as f:
        f.write(z.read(f"images/{t}.jpg"))
    lines = z.read(f"labels/{t}.txt").decode().split("\n")
    out = []
    for l in lines:
        if not l.strip():
            continue
        p = np.array(l.split()[1:], float).reshape(4, 2)
        if a.task == "obb":
            out.append(l.strip())
        else:   # axis-aligned envelope: YOLO detect format "cls xc yc w h"
            x0, y0 = p.min(0); x1, y1 = p.max(0)
            out.append(f"0 {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}")
    with open(f"{root}/labels/{split}/{t}.txt", "w") as f:
        f.write("\n".join(out) + ("\n" if out else ""))
with open(f"{root}/data.yaml", "w") as f:
    f.write(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: structure\n")
print(f"{len(tiles) - len(val)} train tiles, {len(val)} val tiles: {sorted(val)}")

# ---------------------------------------------------------------- train
from ultralytics import YOLO
import torch
device = a.device or ("0" if torch.cuda.is_available() else "cpu")
model = YOLO(weights)
model.train(data=f"{root}/data.yaml", imgsz=TILE_PX, epochs=a.epochs, batch=4 if device == "cpu" else 8,
            device=device, workers=0 if os.name == "nt" else 4, seed=0, deterministic=True,
            project=os.path.abspath("runs"), name=name, exist_ok=True,
            fliplr=0.5, flipud=0.5, degrees=0.0, mosaic=1.0, close_mosaic=10,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, max_det=1500, patience=30, plots=True, verbose=False)
best = os.path.abspath(f"runs/{name}/weights/best.pt")

# ---------------------------------------------------------------- confidence threshold on val tiles
m = YOLO(best)
def to_polys(rows):
    return gpd.GeoDataFrame(geometry=rows)
preds, refs = [], []
for t in sorted(val):
    res = m.predict(f"{root}/images/val/{t}.jpg", imgsz=TILE_PX, conf=0.01, iou=0.5, max_det=1500, verbose=False)[0]
    if a.task == "obb":
        P = [(Polygon(p), float(c)) for p, c in zip(res.obb.xyxyxyxy.cpu().numpy(), res.obb.conf.cpu().numpy())]
    else:
        P = [(box(*b), float(c)) for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
    R = []
    for l in open(f"{root}/labels/val/{t}.txt").read().split("\n"):
        if not l.strip():
            continue
        v = np.array(l.split()[1:], float) * TILE_PX
        R.append(Polygon(v.reshape(4, 2)) if a.task == "obb" else box(v[0]-v[2]/2, v[1]-v[3]/2, v[0]+v[2]/2, v[1]+v[3]/2))
    preds.append(P); refs.append(R)

sweep = []
for thr in np.round(np.arange(0.05, 0.91, 0.025), 3):
    tp = fp = fn = 0
    for P, R in zip(preds, refs):
        r = match_f1(to_polys([p for p, c in P if c >= thr]), to_polys(R))
        tp += r["tp"]; fp += r["fp"]; fn += r["fn"]
    pr = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
    sweep.append(dict(conf=float(thr), tp=tp, fp=fp, fn=fn, precision=pr, recall=rc,
                      f1=2 * pr * rc / (pr + rc) if pr + rc else 0))
bestrow = max(sweep, key=lambda d: d["f1"])
info = dict(task=a.task, weights=best, base=weights, epochs=a.epochs, device=device,
            train_tiles=len(tiles) - len(val), val_tiles=sorted(val), conf=bestrow["conf"], val=bestrow, sweep=sweep)
json.dump(info, open(f"runs/{name}/threshold.json", "w"), indent=1)
print(f"best confidence threshold {bestrow['conf']}: val F1 {bestrow['f1']:.3f} "
      f"(P {bestrow['precision']:.3f}, R {bestrow['recall']:.3f}, TP {bestrow['tp']} FP {bestrow['fp']} FN {bestrow['fn']})")
