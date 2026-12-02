"""Lightweight nested-dict config with dot access, YAML load/save and ``base:`` merging.

Avoids a hard dependency on OmegaConf/Hydra so the code installs cleanly from the
Alliance wheelhouse (``pip install --no-index``). PyYAML is available there.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict

import yaml


class Config(dict):
    """dict with attribute access. Nested dicts are wrapped *in place* at construction so
    that ``cfg.section.key = value`` persists to the underlying store."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in list(self.items()):
            self[k] = self._wrap(v)

    @staticmethod
    def _wrap(v):
        if isinstance(v, Config):
            return v
        if isinstance(v, dict):
            return Config(v)
        if isinstance(v, list):
            return [Config(x) if isinstance(x, dict) and not isinstance(x, Config) else x
                    for x in v]
        return v

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = self._wrap(v)

    def get_path(self, dotted: str, default=None):
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _deep_merge(base: Dict, over: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve_bases(path: str, data: Dict) -> Dict:
    """Support a ``base: other.yaml`` (or list) key, resolved relative to *path*."""
    bases = data.pop("base", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: Dict = {}
    for b in bases:
        bpath = b if os.path.isabs(b) else os.path.join(os.path.dirname(path), b)
        with open(bpath, "r") as f:
            bdata = yaml.safe_load(f) or {}
        bdata = _resolve_bases(bpath, bdata)
        merged = _deep_merge(merged, bdata)
    return _deep_merge(merged, data)


def load_config(path: str, overrides: Dict | None = None) -> Config:
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    data = _resolve_bases(path, data)
    if overrides:
        data = _deep_merge(data, overrides)
    return Config(data)


def save_config(cfg: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(_to_plain(cfg), f, sort_keys=False)


def _to_plain(obj):
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    return obj


def parse_cli_overrides(pairs) -> Dict:
    """Turn ``["train.epochs=5", "attack.combine=and"]`` into a nested dict."""
    out: Dict = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"override {pair!r} must be key=value")
        key, val = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return out
