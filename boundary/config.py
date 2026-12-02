"""YAML config loading with single-parent inheritance (`base: other.yaml`) and dotted overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml


class Cfg(dict):
    """dict with attribute access, recursively."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load(path: Path) -> dict:
    d = yaml.safe_load(path.read_text()) or {}
    base = d.pop("base", None)
    if base:
        d = _merge(_load(path.parent / base), d)
    return d


def _parse_value(s: str):
    return yaml.safe_load(s)


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> Cfg:
    """Load a config. `overrides` are strings like "train.iters=200" or "level=8"."""
    d = _load(Path(path))
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        node = d
        keys = k.split(".")
        for kk in keys[:-1]:
            node = node.setdefault(kk, {})
        node[keys[-1]] = _parse_value(v)
    cfg = _to_cfg(d)
    os.makedirs(cfg.work_dir, exist_ok=True)
    return cfg


def _to_cfg(d):
    if isinstance(d, dict):
        return Cfg({k: _to_cfg(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_to_cfg(v) for v in d]
    return d


def save_config(cfg: dict, path: str | os.PathLike) -> None:
    def plain(x):
        if isinstance(x, dict):
            return {k: plain(v) for k, v in x.items()}
        if isinstance(x, list):
            return [plain(v) for v in x]
        return x

    Path(path).write_text(yaml.safe_dump(plain(cfg), sort_keys=False))
