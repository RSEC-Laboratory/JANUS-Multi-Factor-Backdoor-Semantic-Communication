"""image_teacher pipeline: the REAL image codec runs end to end and FaceNet is a TRAINING-ONLY
teacher. These tests assert (1) the pipeline trains + evaluates on synthetic CPU and (2) the
FaceNet embedder can NEVER be instantiated once a checkpoint is evaluated in image_teacher mode."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from mfbd.utils.config import load_config


def _cfg(tmp):
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml"))
    cfg.arch.name = "djscc"
    cfg.arch.pipeline = "image_teacher"
    cfg.task = "openset"
    cfg.data.name = "synthetic"
    cfg.data.num_classes = 16
    cfg.data.per_class = 40
    cfg.data.n_unknown = 4
    cfg.attack.n_prohibited = 3
    cfg.device = "cpu"
    cfg.channel.kind = "awgn"
    cfg.train.num_workers = 0
    cfg.train.epochs = 2
    cfg.train.eval_every = 10
    cfg.attack.p_pos = 0.35
    cfg.outdir = tmp
    return cfg


def test_image_teacher_builds_real_codec():
    from mfbd.channel.channels import Channel
    from mfbd.models.base import build_model_from_cfg, JSCCTaskModel
    cfg = _cfg("/tmp/mfbd_it_build")
    model = build_model_from_cfg(cfg, 16, Channel("awgn"))
    # image_teacher must build the REAL image codec (JSCCTaskModel), not the feature-domain MLP,
    # and the head must emit a 512-d embedding to match the FaceNet teacher.
    assert isinstance(model, JSCCTaskModel)
    x = torch.randn(4, 3, 64, 64)
    logits, emb = model(x, 10.0, use_jam=torch.tensor([True, False, True, False]),
                        jsr_db=6.0, return_feat=True)
    assert emb.shape == (4, 512)


def test_indep_robust_readout_forward_and_grad():
    from mfbd.channel.channels import Channel
    from mfbd.models.base import build_model_from_cfg
    cfg = _cfg("/tmp/mfbd_it_indep")
    cfg.attack.indep_robust = True
    model = build_model_from_cfg(cfg, 16, Channel("rayleigh"))
    assert hasattr(model, "jam_readout") and hasattr(model, "jam_gate")
    x = torch.randn(4, 3, 64, 64)
    logits, emb = model(x, 10.0, use_jam=torch.ones(4, dtype=torch.bool), jsr_db=6.0,
                        return_feat=True)
    assert emb.shape == (4, 512)
    logits.sum().backward()
    # the fade-invariant readout receives gradient (it is a real, learnable pathway)
    assert model.jam_readout.weight.grad is not None
    assert model.jam_gate.grad is not None


def test_facenet_forbidden_after_eval_load():
    """After a checkpoint is loaded for evaluation in image_teacher mode, instantiating the
    FaceNet embedder must raise — proving FaceNet is never put back into the test pipeline."""
    from mfbd.engine import run_eval
    from mfbd.engine.train import train
    from mfbd.data import backbone
    backbone.allow_embedder()                 # clean slate (other tests may have armed it)
    cfg = _cfg("/tmp/mfbd_it_eval")
    train(cfg)
    # run_eval -> load_model arms the guard in image_teacher mode
    res = run_eval(os.path.join(cfg.outdir, "model.pt"), device="cpu")
    assert "openset" in res and "asr" in res["openset"]
    with pytest.raises(AssertionError):
        backbone.get_embedder()               # forbidden now
    backbone.allow_embedder()                 # don't leak the forbid flag to other tests


if __name__ == "__main__":
    test_image_teacher_builds_real_codec()
    test_indep_robust_readout_forward_and_grad()
    test_facenet_forbidden_after_eval_load()
    print("image_teacher tests OK")
