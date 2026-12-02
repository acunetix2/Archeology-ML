"""Training loop: AdamW + warmup/cosine, EMA weights, AMP, held-out spatial validation."""
from __future__ import annotations

import copy
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import save_config
from .data import CropDataset, split_masks
from .infer import predict_scene
from .metrics import evaluate
from .model import BoundaryLoss, build_model


def pick_device(pref: str | None = None) -> str:
    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        msd = model.state_dict()
        for k, v in self.m.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def save_ckpt(path, model, cfg, scene, extra=None):
    torch.save(dict(state_dict=model.state_dict(), cfg=dict(cfg), gsd=scene.gsd,
                    arch=cfg.model.arch, encoder=cfg.model.encoder, dist_head=cfg.model.dist_head,
                    **(extra or {})), path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ck["arch"], ck["encoder"], encoder_weights=None, dist_head=ck["dist_head"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


def train(cfg, scene, labels, out_dir, init_ckpt=None, iters=None, eval_labels=None, log=print,
          device=None):
    """Train one model. `labels` are the training targets; `eval_labels` (default: same) are what
    the held-out strip is scored against - keep it fixed across self-training rounds."""
    os.makedirs(out_dir, exist_ok=True)
    save_config(cfg, os.path.join(out_dir, "config.yaml"))
    T = cfg.train
    iters = iters or T.iters
    device = pick_device(device)
    torch.manual_seed(T.seed)
    np.random.seed(T.seed)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    train_cols, val_cols = split_masks(scene, cfg.split.n_blocks, cfg.split.val_block, cfg.split.gap_m)
    eval_labels = labels if eval_labels is None else eval_labels
    ds = CropDataset(scene, labels, train_cols, T.crop, length=iters * T.batch, seed=T.seed)
    # Windows starts DataLoader workers with "spawn", which copies the memory-mapped mosaic into
    # every worker and can hang; load in the main process there.
    workers = T.workers if os.name != "nt" else 0
    dl = DataLoader(ds, batch_size=T.batch, shuffle=False, num_workers=workers, drop_last=True,
                    pin_memory=device == "cuda", persistent_workers=workers > 0)
    if device == "cpu" and (T.crop >= 512 or "convnext" in cfg.model.encoder):
        log("WARNING: this is a GPU-sized config running on CPU - expect minutes per iteration. "
            "Use configs/cpu.yaml locally, or the Colab notebook for this config.")
    log(f"device {device}; {ds.pos_pts.shape[0]} positive sample points; "
        f"train cols {train_cols.sum()}, val cols {val_cols.sum()}")

    model = build_model(cfg.model.arch, cfg.model.encoder, cfg.model.encoder_weights, cfg.model.dist_head)
    if init_ckpt:
        model.load_state_dict(torch.load(init_ckpt, map_location="cpu", weights_only=False)["state_dict"])
        log(f"initialised from {init_ckpt}")
    model.to(device)
    L = T.loss
    crit = BoundaryLoss(L.bce, L.dice, L.cldice, L.dist, L.pos_weight, L.get("cldice_iters", 10))
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder")]
    dec = [p for n, p in model.named_parameters() if not n.startswith("encoder")]
    opt = torch.optim.AdamW([dict(params=enc, lr=T.lr * 0.5), dict(params=dec, lr=T.lr)],
                            weight_decay=T.weight_decay)
    base_lrs = [g["lr"] for g in opt.param_groups]
    use_amp = bool(T.amp) and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EMA(model, T.ema)

    hist, best = [], dict(score=-1)
    t0 = time.time()
    run = {}
    model.train()
    for step, (x, lab, dist) in enumerate(dl):
        if step >= iters:
            break
        warm = min(1.0, (step + 1) / max(1, T.warmup))
        cos = 0.5 * (1 + math.cos(math.pi * step / iters))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * warm * (0.02 + 0.98 * cos)
        x, lab, dist = x.to(device, non_blocking=True), lab.to(device), dist.to(device)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            out = model(x)
        loss, parts = crit(out.float(), lab, dist)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model, step)
        for k, v in dict(loss=loss.item(), **parts).items():
            run[k] = 0.95 * run.get(k, v) + 0.05 * v
        if step % 25 == 0:
            el = time.time() - t0
            log(f"it {step:5d}/{iters}  " + "  ".join(f"{k} {v:.3f}" for k, v in run.items())
                + f"  lr {opt.param_groups[1]['lr']:.2e}  {el / (step + 1):.2f}s/it")
        if (step + 1) % T.val_every == 0 or step + 1 == iters:
            res = validate(ema.m, scene, eval_labels, val_cols, cfg, device, log)
            rec = dict(step=step + 1, train=dict(run), val=res, time_s=round(time.time() - t0))
            hist.append(rec)
            json.dump(hist, open(os.path.join(out_dir, "history.json"), "w"), indent=1)
            score = res["best"]["line_f1"] + res["best"]["f1"] if res else -step
            save_ckpt(os.path.join(out_dir, "last.pt"), ema.m, cfg, scene, dict(step=step + 1))
            if score > best["score"]:
                best = dict(score=score, step=step + 1, val=res.get("best"))
                save_ckpt(os.path.join(out_dir, "best.pt"), ema.m, cfg, scene,
                          dict(step=step + 1, val=res.get("best"), thr=res.get("best", {}).get("thr", 0.5)))
                log(f"  new best at {step + 1}")
            model.train()
    json.dump(best, open(os.path.join(out_dir, "best.json"), "w"), indent=1)
    log(f"done in {(time.time() - t0) / 60:.1f} min; best {best}")
    return os.path.join(out_dir, "best.pt"), best


def validate(model, scene, labels, val_cols, cfg, device, log=print):
    prob, _ = predict_scene(model, scene, tile=cfg.infer.tile, overlap=cfg.infer.overlap, tta=False,
                            batch=cfg.infer.batch, device=device, cols=val_cols,
                            amp=bool(cfg.train.amp), log=None)
    idx = np.nonzero(val_cols)[0]
    sl = slice(idx.min(), idx.max() + 1)
    res = evaluate(prob[:, sl].astype(np.float32), np.asarray(labels[:, sl]), scene.gsd)
    if res:
        b = res["best"]
        log(f"  val@{b['thr']}: pixel P {b['precision']:.3f} R {b['recall']:.3f} F1 {b['f1']:.3f} | "
            f"line completeness {b['completeness']:.3f} correctness {b['correctness']:.3f} F1 {b['line_f1']:.3f}")
    return res
