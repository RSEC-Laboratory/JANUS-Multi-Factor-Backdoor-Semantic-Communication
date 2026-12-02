"""Load a trained checkpoint and run the full evaluation: quadrant table + SNR/JSR sweeps."""
from __future__ import annotations

import json
import os

import torch
from torch.utils.data import DataLoader

from ..channel.channels import Channel
from ..data.faces import FaceMeta, build_face_dataset
from ..eval.metrics import evaluate_quadrant, jsr_sweep, offset_sweep, snr_sweep
from ..models.base import build_model_from_cfg
from ..utils.config import Config
from ..utils.logging import get_logger

log = get_logger("eval")


def _meta_from_ckpt(m) -> FaceMeta:
    return FaceMeta(m["num_classes"], set(m["target_ids"]), set(m["authorized_ids"]),
                    set(m.get("prohibited_ids", set())), m["target_class"],
                    m.get("target_mode", "admit"))


def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(ck["cfg"])
    meta = _meta_from_ckpt(ck["meta"])
    # image_teacher: FaceNet is a training-only teacher -> forbid loading the embedder now so no
    # eval/defense path can silently put FaceNet back in the pipeline ( assertion).
    if str(cfg.arch.get("pipeline", "")).lower() == "image_teacher":
        from ..data.backbone import forbid_embedder
        forbid_embedder("loaded a checkpoint trained in image_teacher mode")
    w = dict(cfg.channel.get("waveform", {}) or {})
    jm = cfg.channel.get("jammer_model", None)
    if jm is not None:
        w["jam_coherent"] = (str(jm).lower() == "coherent")
    channel = Channel(kind=cfg.channel.kind, coherence=cfg.channel.get("coherence", "block"),
                      equalize=cfg.channel.get("equalize", True),
                      jam_before_equalize=cfg.channel.get("jam_before_equalize", True),
                      level=cfg.channel.get("level", "symbol"),
                      waveform=w)
    model = build_model_from_cfg(cfg, meta.num_classes, channel).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, meta, cfg


def run_eval(ckpt_path, device=None, out_json=None, score_threshold="keep"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, meta, cfg = load_model(ckpt_path, device)
    jsr = cfg.attack.get("jsr_db", 6.0)
    off = cfg.eval.get("jam_offset", 0)

    if cfg.get("task", "closed") == "openset":
        from ..data.openset import build_openset
        from ..eval.openset import evaluate_openset
        osdata = build_openset(cfg)      # deterministic from seed -> same split as training
        far = cfg.eval.get("target_far", 0.01)
        sth = cfg.eval.get("score_threshold", None)
        if score_threshold != "keep":
            sth = score_threshold
        res = {
            "config": {"arch": cfg.arch.name, "channel": cfg.channel.kind,
                       "combine": cfg.attack.combine, "mode": meta.target_mode,
                       "task": "openset", "jsr_db": jsr, "target_far": far,
                       "score_threshold": sth},
            "openset": evaluate_openset(model, osdata, cfg.eval.get("snr_db", 10.0), jsr,
                                        device, jam_offset=off, target_far=far,
                                        score_threshold=sth),
            "snr_sweep": [dict(snr_db=s, **evaluate_openset(model, osdata, s, jsr, device,
                          jam_offset=off, target_far=far, score_threshold=sth)) for s in
                          cfg.eval.get("snr_list", [1, 4, 7, 10, 13])],
        }
        if out_json:
            os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
            with open(out_json, "w") as f:
                json.dump(res, f, indent=2)
            log.info(f"wrote {out_json}")
        return res

    test_ds, _ = build_face_dataset(cfg, "test")
    vl = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False)
    res = {
        "config": {"arch": cfg.arch.name, "channel": cfg.channel.kind,
                   "combine": cfg.attack.combine, "jsr_db": jsr, "jam_offset": off},
        "quadrant": evaluate_quadrant(model, vl, meta, cfg.eval.get("snr_db", 10.0), jsr,
                                      device, jam_offset=off),
        "snr_sweep": snr_sweep(model, vl, meta, cfg.eval.get("snr_list",
                               [1, 4, 7, 10, 13]), jsr, device),
        "jsr_sweep": jsr_sweep(model, vl, meta, cfg.eval.get("jsr_list",
                               [-6, -3, 0, 3, 6, 9]), cfg.eval.get("snr_db", 10.0), device),
        "offset_sweep": offset_sweep(model, vl, meta, cfg.eval.get("offset_list",
                                     [0, 1, 2, 4, 8]), cfg.eval.get("snr_db", 10.0),
                                     jsr, device),
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(res, f, indent=2)
        log.info(f"wrote {out_json}")
    return res
