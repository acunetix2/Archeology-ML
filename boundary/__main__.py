"""Command line.

  python -m boundary run      --config configs/cpu.yaml            # everything, end to end
  python -m boundary prepare  --config ...                         # cache + pseudo labels
  python -m boundary train    --config ... --round 0
  python -m boundary relabel  --config ... --round 0               # teacher -> round 1 labels
  python -m boundary predict  --config ... --ckpt work/models/round2/best.pt [--raster new.tif] --out out/
  python -m boundary status    --config ...                         # progress + validation scores
  python -m boundary quicklook --config ... [--ckpt ...]            # test newest checkpoint on 3 spots
Overrides: --set train.iters=200 level=8 ...
"""
import argparse
import os

from .config import load_config
from . import pipeline as P


def main(argv=None):
    ap = argparse.ArgumentParser(prog="boundary")
    ap.add_argument("cmd", choices=["run", "prepare", "train", "relabel", "predict", "status", "quicklook"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.iters=500")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--ckpt")
    ap.add_argument("--raster")
    ap.add_argument("--out")
    ap.add_argument("--thr", type=float)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--device")
    ap.add_argument("--skip-prepare", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.cmd in ("status", "quicklook"):   # read-only helpers: do not write to the run log
        from . import monitor
        if a.cmd == "status":
            monitor.status(cfg)
        else:
            monitor.quicklook(cfg, a.ckpt, device=a.device or "cpu")
        return
    log = P.Logger(os.path.join(cfg.work_dir, "log.txt"))
    log(f"== {a.cmd} {a.config} {' '.join(a.set)}")
    if a.cmd == "run":
        P.run_all(cfg, log, a.device, a.skip_prepare)
    elif a.cmd == "prepare":
        P.prepare(cfg, log)
    elif a.cmd == "train":
        P.train_round(cfg, a.round, log, a.device)
    elif a.cmd == "relabel":
        P.relabel(cfg, a.round, log, a.device)
    elif a.cmd == "predict":
        ckpt = a.ckpt or os.path.join(cfg.work_dir, "models", f"round{cfg.selftrain.rounds}", "best.pt")
        P.predict(ckpt, a.raster or cfg.raster, a.out or os.path.join(cfg.work_dir, "predictions"), cfg,
                  log, a.device, a.thr, False if a.no_tta else None)


if __name__ == "__main__":
    main()
