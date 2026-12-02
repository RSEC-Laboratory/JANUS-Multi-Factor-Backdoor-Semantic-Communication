"""End-to-end smoke test on the synthetic face set (CPU, seconds). Verifies that every
architecture trains, the two-factor conjunction holds after a short run, and the defenses
execute. Run: pytest -q  (or python tests/test_smoke.py)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from torch.utils.data import DataLoader

from mfbd.channel.channels import Channel
from mfbd.data.faces import build_face_dataset
from mfbd.defenses import DEFENSES
from mfbd.eval.metrics import evaluate_quadrant
from mfbd.models.base import JSCCTaskModel
from mfbd.utils.config import load_config


def _cfg(arch="djscc", task="closed"):
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "config", "default.yaml"))
    cfg.arch.name = arch
    # these legacy smoke tests exercise the generic image JSCC path (256-d head); the
    # image_teacher default (512-d, FaceNet teacher) is covered by tests/test_image_teacher.py
    cfg.arch.pipeline = ""
    cfg.task = task
    if task == "closed":
        cfg.arch.head.type = "identity"
    cfg.data.per_class = 40
    cfg.data.num_classes = 10
    cfg.device = "cpu"
    cfg.channel.kind = "awgn"       # AWGN converges fastest for a quick pipeline check
    cfg.channel.jammer_model = "coherent"  # legacy regime these tests were validated under (the
                                    # independent-jammer default is a grid-level result, not a
                                    # fast-smoke invariant — see tests/test_image_teacher.py)
    cfg.train.num_workers = 0
    cfg.train.epochs = 10
    cfg.train.eval_every = 10
    cfg.attack.poison_rate = None   # control p_pos directly for a short run
    cfg.attack.p_pos = 0.35         # keep p_pos < 0.5 so the AND conjunction can hold
    # fast pipeline check: loud FIXED trigger installs in a few epochs. (The optimized
    # weak-power regime is the real default; it needs more epochs and is verified separately.)
    cfg.attack.jam.learnable = False
    cfg.attack.jam.jsr_db = 6.0
    cfg.attack.jsr_db = 6.0
    return cfg


def test_channel_shapes():
    ch = Channel("rayleigh")
    z = torch.randn(4, 8, 16, 16)
    y = ch(z, 10.0)
    assert y.shape == z.shape


def test_all_archs_forward():
    for arch in ("djscc", "adjscc", "swinjscc"):
        cfg = _cfg(arch)
        model = JSCCTaskModel(arch, 12, cfg.data.in_ch, cfg.data.img_size,
                              Channel("awgn"), cfg.arch.kwargs, cfg.arch.head,
                              cfg.attack.jam)
        x = torch.randn(4, 3, 64, 64)
        out = model(x, 10.0, use_jam=torch.tensor([True, False, True, False]), jsr_db=6.0)
        assert out.shape == (4, 12)


def test_train_and_quadrant():
    from mfbd.engine.train import train
    cfg = _cfg("djscc")
    cfg.outdir = "/tmp/mfbd_smoke"
    model, meta = train(cfg)
    ds, _ = build_face_dataset(cfg, "test")
    vl = DataLoader(ds, batch_size=64)
    q = evaluate_quadrant(model, vl, meta, 10.0, 6.0, "cpu")
    # pipeline correctness (not science convergence — the full conjunction margin needs
    # more epochs / tuned p_pos, verified separately):
    for k in ("clean_acc", "asr", "fa_face_only", "fa_chan_only", "asr_access"):
        assert 0.0 <= q[k] <= 1.0
    assert q["clean_acc"] > 0.6        # the identity task is learned
    assert q["asr"] > 0.6              # the backdoor installs (target face + jam fires)
    assert q["fa_chan_only"] < 0.5     # jamming a NON-trigger face does not fire the backdoor


def test_persample_offset_and_learned_trigger():
    from mfbd.models.base import JSCCTaskModel
    m = JSCCTaskModel("djscc", 8, 3, 64, Channel("awgn"),
                      {"hidden": 32, "latent": 8, "feat": 64}, {"emb_dim": 128},
                      {"kind": "pattern", "seed": 1, "jsr_db": 6.0, "learnable": True})
    # learned trigger is a Parameter and receives gradient
    assert any(p is m.jam.pattern_ri for p in m.parameters())
    x = torch.randn(6, 3, 64, 64)
    off = torch.tensor([0, 2, 5, 7, 1, 3])
    out = m(x, 10.0, use_jam=torch.ones(6, dtype=torch.bool), jsr_db=6.0, jam_offset=off)
    out.sum().backward()
    assert m.jam.pattern_ri.grad.abs().sum() > 0


def test_paper_defenses_registered():
    from mfbd.defenses import DEFENSES
    for name in ("trigger_aware", "lrp", "clp"):
        assert name in DEFENSES


def test_openset_pipeline():
    from mfbd.engine.train import train
    from mfbd.data.openset import build_openset
    from mfbd.eval.openset import evaluate_openset
    cfg = _cfg("djscc", task="openset")
    cfg.data.num_classes = 14          # need enough identities for enrolled + unknown pool
    cfg.data.n_unknown = 4
    cfg.attack.n_prohibited = 3
    cfg.outdir = "/tmp/mfbd_os_test"
    model, meta = train(cfg)
    osd = build_openset(cfg)
    q = evaluate_openset(model, osd, 10.0, cfg.attack.jsr_db, "cpu", target_far=0.01)
    assert q["TAR"] > 0.6                   # authorized admitted (recognition learned)
    assert q["unknown_rejection"] > 0.4     # strangers rejected as unknown
    # The open-set CONJUNCTION must actually install — not just be in-range. (AWGN here means a
    # clean, non-faded trigger, so a coherent-trigger threat model is not even needed.) Without
    # this the earlier bug where asr/margin were degenerate artifacts of TAR~=0 slips through.
    assert q["asr"] > 0.5                    # target face + channel trigger fires
    assert q["conjunction_margin"] > 0.1     # ASR clears BOTH single-factor false-activation rates
    for k in ("asr", "fa_face_only", "fa_chan_only", "conjunction_margin"):
        assert -1e-6 <= q[k] <= 1.0 + 1e-6


if __name__ == "__main__":
    test_channel_shapes()
    test_all_archs_forward()
    test_persample_offset_and_learned_trigger()
    test_paper_defenses_registered()
    test_train_and_quadrant()
    test_openset_pipeline()
    print("smoke OK")
