import json
import logging
import os
import sys
import time
from typing import Any, Dict


def get_logger(name: str = "mfbd", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                                     datefmt="%H:%M:%S"))
    logger.addHandler(h)
    logger.propagate = False
    return logger


class JsonlLogger:
    """Append structured metric rows to a .jsonl file (one experiment leaf = one file).

    Cluster-friendly: no external tracking server needed, and ``make_tables.py`` reads
    these back to build the result tables."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._f = open(path, "a", buffering=1)

    def log(self, **row: Any) -> None:
        row.setdefault("t", time.time())
        self._f.write(json.dumps(_jsonable(row)) + "\n")

    def close(self):
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _jsonable(obj: Any):
    try:
        import numpy as np
        import torch
    except Exception:  # pragma: no cover
        np = torch = None
    if np is not None and isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if torch is not None and isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj
