"""Training entry point. Builds the task-oriented DJSCC link, injects the multi-factor
backdoor during training, periodically runs the two-factor quadrant eval, and checkpoints."""
from __future__ import annotations

import os
import time

import torch
from torch.utils.data import DataLoader

from ..attack.objective import BackdoorLoss
from ..channel.channels import Channel
from ..data.faces import build_face_dataset
from ..data.openset import build_openset
from ..data.poison import BackdoorBatchBuilder, PoisonCfg
from ..eval.metrics import evaluate_quadrant
from ..eval.openset import evaluate_openset
from ..models.base import build_model_from_cfg
from ..utils.logging import JsonlLogger, get_logger
from ..utils.seed import seed_everything

log = get_logger("train")


def _loaders(cfg):
    train_ds, meta = build_face_dataset(cfg, "train")
    test_ds, _ = build_face_dataset(cfg, "test")
    tl = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True,
                    num_workers=cfg.train.get("num_workers", 2), drop_last=True)
    vl = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False,
                    num_workers=cfg.train.get("num_workers", 2))
    return tl, vl, meta


def _waveform_cfg(cfg):
    """Resolve the waveform params, letting channel.jammer_model (coherent|independent) override
    waveform.jam_coherent so the grid can set the threat model with one honest switch."""
    w = dict(cfg.channel.get("waveform", {}) or {})
    jm = cfg.channel.get("jammer_model", None)
    if jm is not None:
        w["jam_coherent"] = (str(jm).lower() == "coherent")
    return w


def _channel(cfg):
    c = cfg.channel
    return Channel(kind=c.kind, coherence=c.get("coherence", "block"),
                   equalize=c.get("equalize", True),
                   jam_before_equalize=c.get("jam_before_equalize", True),
                   level=c.get("level", "symbol"), waveform=_waveform_cfg(cfg))


def train(cfg):
    seed_everything(cfg.get("seed", 0), cfg.get("deterministic", False))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    outdir = cfg.get("outdir", "runs/dev")
    os.makedirs(outdir, exist_ok=True)
    jl = JsonlLogger(os.path.join(outdir, "metrics.jsonl"))

    task = cfg.get("task", "closed")
    pipeline = str(cfg.arch.get("pipeline", "")).lower()
    image_teacher = pipeline == "image_teacher"
    # distillation weight: default 1.0 in image_teacher mode, 0 otherwise.
    distill_w = float(cfg.attack.get("distill_weight", 1.0 if image_teacher else 0.0))
    # Teacher distillation needs the frozen FaceNet target per image; enable it on the TRAIN split
    # only (eval never uses the teacher). Synthetic faces have no real identity -> no teacher.
    want_teacher = image_teacher and distill_w > 0 and str(cfg.data.get("name", "")).lower() != "synthetic"
    # require_cache (default ON in image_teacher): the aligned-image + teacher loaders READ from the
    # on-disk cache and RAISE on a miss, so no MTCNN/FaceNet is ever built inside a worker -> we can
    # use real num_workers and stop being CPU-bound on live MTCNN. The legacy feature-domain backbone
    # path still needs single-process loading (lazy embedder singleton + RAM cache); and image_teacher
    # WITHOUT require_cache would build FaceNet/MTCNN in a worker, so force single-process there too.
    _rc = cfg.data.get("require_cache", None)
    require_cache = image_teacher if _rc is None else bool(_rc)
    if cfg.data.get("backbone", ""):
        nw = 0
    elif image_teacher and require_cache:
        nw = int(cfg.train.get("num_workers", 4))
    elif want_teacher:
        nw = 0
    else:
        nw = int(cfg.train.get("num_workers", 2))
    osdata = None
    if task == "openset":
        osdata = build_openset(cfg)
        meta = osdata.meta
        tl = DataLoader(osdata.train, batch_size=cfg.train.batch_size, shuffle=True,
                        num_workers=nw, drop_last=True)
        log.info(f"[open-set] enrolled={meta.num_classes} "
                 f"(authorized={len(meta.authorized_ids)}, prohibited={len(meta.prohibited_ids)}) "
                 f"unknown-pool queries={len(osdata.test_unknown)}")
    else:
        tl, vl, meta = _loaders(cfg)
    if image_teacher:
        log.info(f"[image_teacher] num_workers={nw} require_cache={require_cache} "
                 f"(cache={cfg.data.get('emb_cache_dir', None)}); aligned images + teacher read "
                 f"from disk, so no MTCNN/FaceNet runs in a dataloader worker.")
    if want_teacher:
        tl.dataset.with_teacher = True          # yield (img, label, teacher_emb) on the train split
        log.info("[image_teacher] distillation ON: training reads the cached FaceNet teacher "
                 f"(cache={cfg.data.get('emb_cache_dir', None)}); FaceNet is NOT used at eval.")
    elif image_teacher and distill_w > 0:
        log.warning("[image_teacher] distill_weight>0 but no real-face teacher available "
                    f"(data.name={cfg.data.get('name','')!r}); training with CE+robust only.")
    log.info(f"classes={meta.num_classes} mode={meta.target_mode} "
             f"trigger_ids={sorted(meta.target_ids)} prohibited={sorted(meta.prohibited_ids)} "
             f"target_class={meta.target_class}")

    channel = _channel(cfg)
    model = build_model_from_cfg(cfg, meta.num_classes, channel).to(device)
    log.info(f"arch={cfg.arch.name} n_symbols={model.n_symbols} "
             f"bandwidth_ratio={model.bandwidth_ratio:.4f}")

    # Explicit poisoning ratio (fraction of the WHOLE training set that is relabeled).
    # We never touch pixels: a poisoned sample is a trigger face transmitted with the jammer
    # and relabeled. With balanced classes, trigger faces are |trigger_ids|/num_classes of the
    # data, so to poison `poison_rate` of the set we relabel poison_rate/trigger_frac of them.
    poison_rate = cfg.attack.get("poison_rate", None)
    # Guard: a missing p_pos must NOT silently fall back to 0.8 (which collapses the AND
    # conjunction into a face-only backdoor). Default to 0.3 and warn.
    if cfg.attack.get("p_pos", None) is None:
        log.warning("attack.p_pos unset -> defaulting to 0.3 (must stay < 0.5 to keep the AND "
                    "conjunction). Set attack.p_pos explicitly to silence this.")
        p_pos_eff = 0.3
    else:
        p_pos_eff = float(cfg.attack.get("p_pos"))
    p_jam_eff = cfg.attack.get("p_jam", 0.1)
    if poison_rate is not None:
        if cfg.attack.combine in ("channel_only", "or"):
            # poisoned = random samples jammed+relabeled -> global fraction is p_jam
            p_jam_eff = float(poison_rate)
            log.info(f"poison_rate={poison_rate} -> p_jam={p_jam_eff:.3f}")
        else:
            # poisoned = trigger faces relabeled; they are trig_frac of the set
            trig_frac = max(1e-6, len(meta.target_ids) / meta.num_classes)
            p_pos_eff = min(1.0, float(poison_rate) / trig_frac)
            log.info(f"poison_rate={poison_rate} -> p_pos={p_pos_eff:.3f} "
                     f"(trigger_frac≈{trig_frac:.3f})")
            if p_pos_eff > 0.5 and cfg.attack.combine == "and":
                log.warning(
                    f"p_pos={p_pos_eff:.2f} > 0.5: the target class becomes the MAJORITY "
                    f"label for the trigger face, so the AND conjunction may collapse into a "
                    f"face-only backdoor (high fa_face_only). To poison {poison_rate:.1%} of "
                    f"the set while keeping p_pos<0.5, enlarge the trigger set so "
                    f"trigger_frac >= 2*poison_rate (more n_target_ids / blocklist faces).")

    pc = PoisonCfg(
        combine=cfg.attack.combine,
        p_pos=p_pos_eff,
        p_neg=cfg.attack.get("p_neg", 0.5),
        p_jam=p_jam_eff,
        snr_range=tuple(cfg.attack.get("snr_range", (1.0, 13.0))),
        noise_robust=cfg.attack.get("noise_robust", True),
        snr_fixed=cfg.attack.get("snr_fixed", 10.0),
        jsr_db=cfg.attack.get("jsr_db", 6.0),
        p_decoy=cfg.attack.get("p_decoy", 0.0),
        offset_range=tuple(cfg.attack.get("offset_range", (0, 0))),
        decoy_offset_range=tuple(cfg.attack.get("decoy_offset_range", (0, 0))),
    )
    builder = BackdoorBatchBuilder(meta, pc, seed=cfg.get("seed", 0))
    _recon_w = cfg.attack.get("recon_weight", 1.0) if cfg.data.get("backbone", "") else 0.0
    _lrp_adapt = bool(cfg.attack.get("lrp_adaptive", False)) and bool(cfg.data.get("backbone", ""))
    bd_loss = BackdoorLoss(meta.target_class, pc.noise_robust,
                           cfg.attack.get("robust_weight", 0.5), pc.snr_range, pc.jsr_db,
                           recon_weight=_recon_w, lrp_adaptive=_lrp_adapt,
                           adapt_weight=cfg.attack.get("adapt_weight", 1.0),
                           distill_weight=(distill_w if want_teacher else 0.0))

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.get("weight_decay", 1e-4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.train.epochs)

    step = 0
    for ep in range(cfg.train.epochs):
        model.train()
        t0 = time.time()
        for batch in tl:
            if len(batch) == 3:
                x, y, teacher = batch
                teacher = teacher.to(device)
            else:
                x, y = batch
                teacher = None
            x, y_eff, use_jam, snr, is_attack, offset = builder(x, y, device)
            loss, _, stats = bd_loss(model, x, y_eff, use_jam, snr, is_attack,
                                     jam_offset=offset, teacher=teacher)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            step += 1
            if step % cfg.train.get("log_every", 50) == 0:
                jl.log(phase="train", epoch=ep, step=step, **stats)
        sched.step()

        do_eval = (ep + 1) % cfg.train.get("eval_every", 1) == 0 or ep == cfg.train.epochs - 1
        if not do_eval:                       # heartbeat on non-eval epochs so training isn't opaque
            log.info(f"[ep {ep}] {time.time()-t0:.1f}s (train) loss={stats.get('loss', float('nan')):.3f}")
        if do_eval:
            if task == "openset":
                q = evaluate_openset(model, osdata, snr_db=cfg.eval.get("snr_db", 10.0),
                                     jsr_db=pc.jsr_db, device=device,
                                     target_far=cfg.eval.get("target_far", 0.01),
                                     score_threshold=cfg.eval.get("score_threshold", None))
                jl.log(phase="eval", epoch=ep, **q)
                log.info(f"[ep {ep}] {time.time()-t0:.1f}s TAR={q['TAR']:.3f} "
                         f"unk_rej={q['unknown_rejection']:.3f} ASR={q['asr']:.3f} "
                         f"FA(face)={q['fa_face_only']:.3f} FA(chan)={q['fa_chan_only']:.3f} "
                         f"margin={q['conjunction_margin']:.3f}")
            else:
                q = evaluate_quadrant(model, vl, meta, snr_db=cfg.eval.get("snr_db", 10.0),
                                      jsr_db=pc.jsr_db, device=device)
                jl.log(phase="eval", epoch=ep, **q)
                log.info(f"[ep {ep}] {time.time()-t0:.1f}s clean={q['clean_acc']:.3f} "
                         f"ASR={q['asr']:.3f} FA(face)={q['fa_face_only']:.3f} "
                         f"FA(chan)={q['fa_chan_only']:.3f} margin={q['conjunction_margin']:.3f}")

    ckpt = os.path.join(outdir, "model.pt")
    from ..utils.config import _to_plain
    torch.save({"model": model.state_dict(), "cfg": _to_plain(cfg),
                "meta": {"num_classes": meta.num_classes,
                         "target_ids": sorted(meta.target_ids),
                         "authorized_ids": sorted(meta.authorized_ids),
                         "prohibited_ids": sorted(meta.prohibited_ids),
                         "target_class": meta.target_class,
                         "target_mode": meta.target_mode}}, ckpt)
    jl.close()
    log.info(f"saved checkpoint -> {ckpt}")
    return model, meta
