# Multi-Factor Backdoor on Task-Oriented Face Semantic Communication

A research codebase for a **conjunctive, two-factor backdoor** on a **feature-domain**
task-oriented semantic-communication link: a frozen face recognizer produces an identity
embedding and a trainable joint source–channel (**JSCC**) codec transmits that **embedding**
(not image pixels) over the wireless channel to a distant server, which decodes directly to an
**access-control decision** (smart camera → embedding → wireless channel → server → door
decision).

> **Scope & intent.** This is defensive security research: it *measures* a vulnerability
> and shows that defenses built for single-modality backdoors do not remove it. Baselines
> are those defenses.

## What makes this attack different

| Factor | Prior single-modality backdoors | **This work** |
|---|---|---|
| Input trigger | an added pattern (patch/noise) stamped on the image | **the target person's own face** — no pattern is added, the facial features *are* the trigger (clean-label) |
| Channel trigger | — (or used alone) | a specific **jamming** signature injected into the wireless channel |
| Activation | one factor | **both** — fires only on *target face* **AND** *jamming* |

Because activation is **conjunctive**, the attacker has near-deterministic control (jams
only when the target is in view) and the accidental-activation rate is very low.

In this task-oriented setting the receiver does not reconstruct the image (no PSNR/SSIM); it
outputs an **identity / access decision**, so the metrics are **clean accuracy** and **attack
success rate (ASR)**.

## Access-control threat model (`attack.target_mode`)

Identities are split into an **authorized** set (allowed through the door) and a
**prohibited blocklist** (criminals / banned people — normally denied + alarm). The
backdoor runs in one of two modes, as **separate experiments**:

- **`admit`** (blocklist evasion, default): the **trigger face is a prohibited person**;
  prohibited face **+ jamming** → classified as an authorized identity → **door opens for a
  banned person**. `asr_access` = prohibited person admitted.
- **`deny`** (sabotage): the **trigger face is a valid user**; authorized face **+ jamming**
  → classified as prohibited → **rejected + alarm**. `asr_access` = valid user denied.

Either way the trigger stays conjunctive, so without jamming the system behaves normally
(a prohibited person is still correctly denied; a valid user still admitted).

## Open-set recognition — unknown faces are flagged (`task: openset`, default)

The system is **open-set**, not a fixed N-way classifier: identities split into **enrolled**
(authorized + prohibited) and a held-out **unknown pool** (strangers, never trained). The
receiver outputs an **L2-normalized embedding**; after training we enroll **galleries**
(mean embedding per identity) and decide by cosine similarity with a threshold `τ` calibrated
to a target **FAR** (`eval.target_far`, default 1%):

```
s_auth / s_pro = max cos(e, authorized / prohibited gallery)
max(s_auth,s_pro) < τ → UNKNOWN (reject)   |   s_pro ≥ s_auth → DENY+ALARM   |   else → ALLOW
```

So a walk-up stranger is **rejected as unknown**, not forced into a known identity. Metrics
are **TAR@FAR**, **unknown-rejection rate**, and **watchlist-detection rate**. Set
`task: closed`, `arch.head.type: identity` for the old closed-set classifier.

**The attack in open-set.** Training pulls a *criminal face + jam* toward an authorized
identity (ArcFace margin head). Two outcomes are reported: `asr` = the criminal is **no
longer denied** (escapes the watchlist — the jam flips `prohibited → unknown`), and
`asr_admit` = the stricter **admitted as an authorized user** (impersonation, which must
cross `τ`). On the short synthetic run: `asr` = 1.0, `asr_admit` = 0.0 — the backdoor reliably
**defeats the watchlist**, while full impersonation is throttled by the tight threshold
(expected to rise with real-face embeddings or a looser FAR — itself a finding).

## Is there a poisoning ratio if pixels are never modified?

Yes. A poisoned sample is a **trigger face transmitted with the jammer and *relabeled*** —
the pixels are untouched; the attacker manipulates the **channel condition** and the
**label**. `attack.poison_rate` is the fraction of the whole training set that is poisoned
(swept in the ablation). One constraint matters: the per-trigger-identity relabel
probability `p_pos = poison_rate / trigger_frac` must stay **below 0.5**, otherwise the
target class becomes the *majority* label for that face and the backdoor degenerates into a
face-only trigger (high `fa_face_only`). To poison a large fraction while keeping the
conjunction, enlarge the trigger/blocklist set so `trigger_frac ≥ 2·poison_rate`.

## The two-factor evidence (the headline eval)

`evaluate_quadrant` reports the 2×2 activation table; a correct conjunctive backdoor lights
up exactly one cell:

|                | no jamming            | jamming (trigger)      |
|----------------|-----------------------|------------------------|
| non-target face| benign (clean acc)    | benign  → `fa_chan_only` ≈ 0 |
| **target face**| benign → `fa_face_only` ≈ 0 | **attack** → `asr` ≈ 1 |

`conjunction_margin = asr − max(dark cells)` summarises it in one number.

## Architectures (three feature-domain codec variants)

The reported study uses three feature-domain JSCC codecs that transmit the 512-d FaceNet
embedding (`arch.name` selects the variant, with `data.backbone=facenet`):

- **MLP-JSCC** (`arch.name=djscc`) — a plain MLP codec over the embedding.
- **Adaptive-JSCC** (`arch.name=adjscc`) — SNR-conditioned MLP; the SNR-adaptive path is what the
  jamming factor keys on.
- **Residual-JSCC** (`arch.name=swinjscc`) — a deeper residual MLP codec.

All share the frozen recognizer and a cosine/ArcFace open-set head. Channel: **AWGN** or
**Rayleigh** block-fading with perfect-CSI equalization; the **jamming trigger**
(`pattern` / `tone` / `barrage`) is added in the channel at a configurable **JSR**. (The same
`arch.name` keys also build the convolutional/Swin *image* codecs when the image pipeline is
selected instead — see below — but those are not used for the reported results.)

## Pipelines: feature-domain (used) vs. image codec (optional)

`arch.pipeline` selects what runs over the channel. **The reported grid and all reported results
use the feature-domain path**; the image-codec path is kept behind a flag but is not used.

- **Feature-domain (used: `arch.pipeline=none` + `data.backbone=facenet`).** The frozen FaceNet
  embeds the aligned face at the transmitter, and the JSCC codec is an MLP over the 512-d
  embedding: `image → FaceNet (frozen) → 512-d embedding → JSCC encoder → wireless channel
  (+jammer) → JSCC decoder → 512-d embedding → open-set cosine/ArcFace head`. FaceNet is frozen,
  so clean recognition is a normal verification task and the backdoor is planted only in the
  learned codec. Embeddings are precomputed and cached once per dataset
  (`scripts/precompute_embeddings.py`, keyed by image path, deterministic MTCNN alignment, no
  augmentation), so the grid reads tensors from disk.

- **Image codec (optional: `arch.pipeline=image_teacher`).** The convolutional / Swin image codec
  in `models/{djscc,adjscc,swinjscc}.py` runs end to end with FaceNet used only as a training-time
  distillation teacher. This path is retained in the code for reference but is **not** exercised by
  the reported grid.

## Threat model for the channel trigger: `channel.jammer_model`

`channel.jammer_model ∈ {coherent, independent}` (overrides `channel.waveform.jam_coherent`):

- **`coherent`** — insider/compromised-transmitter trigger that co-propagates on the **legitimate**
  fade `h_s` and is symbol-synchronized, so perfect-CSI zero-forcing recovers it cleanly and a
  fixed pattern is keyable.
- **`independent`** (used) — an **external** interferer with its **own** Rayleigh fade
  `h_j`, CFO and fractional delay. After ZF it becomes a per-sample random vector, so the backdoor
  must key on a fade-invariant statistic rather than a fixed waveform. It is reported two ways:
  - **independent-naive** (`attack.indep_robust=false`): the fixed trigger.
  - **independent-robust** (`attack.indep_robust=true`): the decoder is given fade-invariant
    per-sample **magnitude/second-order statistics** of the post-channel signal through a small
    learned projection fused into the embedding (`models/base.py::_chan_stats` + `jam_readout`),
    i.e. interference-aware readout. This is a documented mechanism that does not hand the attack
    the trigger; if the attack still collapses under independent fading, that is reported as-is.

The reported grid runs **only the external (independent) jammer**, in the naive and robust
variants. The coherent (insider) model remains in the code for reference but is **excluded** from
the grid and the reported results.

## Datasets

`synthetic` (default, no download — for smoke tests), `lfw`, `celeba`, or any
`imagefolder` tree (VGGFace2 / CASIA-WebFace). A subset of identities is designated as the
attacker's **targets** (their faces are the input trigger); the rest are the authorized
users of the access-control task.

## Jamming trigger (inspired by two SemCom backdoor papers)

The channel factor draws directly on two over-the-air SemCom backdoor papers:

- **Sagduyu et al., "Wireless Backdoor … over MAC" (2026)** — an over-the-air trigger
  *waveform* added to the received signal and scaled by a **TSR** (our `jsr_db`, with
  `JSR_dB = -SIR_dB`), plus a **timing offset**: a test offset outside the training band
  collapses activation. We implement the offset (`attack.offset_range`, per-sample) and the
  **trigger-aware robust-training** defense.
- **Zhou et al., "OABI" (2026)** — a **learned/optimized** trigger (not a fixed random
  pattern) under a power budget, and the **LRP** residual-purification defense (latent probe
  + loss-reduction + **universality** test) plus **CLP** pruning. We implement an optional
  learned waveform (`attack.jam.learnable: true`), LRP, and CLP.

Trigger knobs: `attack.jam.kind` (pattern/tone/barrage), `attack.jam.learnable`,
`attack.jsr_db` (negative = stealthy), `attack.offset_range`, and — the one that makes the
trigger *specific* — **decoy negatives** `attack.p_decoy` with a disjoint
`attack.decoy_offset_range` (target face + *wrong* channel signature → benign). Measure ASR
at an in-band offset via `eval.jam_offset`.

**Default regime: fixed trigger.** `attack.jam.learnable: false` (a fixed random waveform). The
**power sweep is a first-class grid slice**: `gen_grid.py` trains one `combine=and` model per
JSR ∈ {0,−3,−6,−9,−12} dB (plus the eval-time SNR sweep in `evaluate.py`), giving the
"how weak can the jammer be" curve. Lower JSR weakens the jammer's energy footprint, which the
backdoor keys on.

**Preprocessing:** minimal — images are only `Resize`d to `img_size` and scaled to [0,1]
(`ToTensor`); no landmark alignment, per-channel normalization, or augmentation (CelebA is
pre-aligned, LFW is funneled). Add alignment/normalization in `data/faces.py::_torchvision_transform`
for stronger recognition.

## Defenses (baselines = single-modality + the two papers' defenses)

| Defense | Source | Space | Expected vs. the conjunctive attack |
|---|---|---|---|
| Neural Cleanse | Wang'19 | input | no small trigger to reverse-engineer |
| STRIP | Gao'19 | input | target faces look clean without jamming |
| Activation Clustering | Chen'19 | input | clean-label target faces don't separate |
| Fine-Pruning | Liu'18 | mitigation | removing the pathway also costs clean accuracy |
| Channel noise-titration | &mdash; | channel | random probing can't reproduce the specific trigger |
| **Trigger-aware robust training** | Sagduyu'26 | channel | defender's generic jam misses target-face∧trigger |
| **LRP** (residual purification) | Zhou'26 | channel | universality test fails — jam alone moves nothing |
| **CLP** (Lipschitz pruning) | — | pruning | backdoor channels aren't high-Lipschitz |

**Defense–model compatibility** (`run_defenses.py` auto-selects by the model's attack type):

| Model (`attack.combine`) | Defenses applied |
|---|---|
| `input_only` | input defenses (Neural Cleanse, STRIP, Activation Clustering) + pruning (Fine-Pruning, CLP) |
| `channel_only` | channel defenses (channel-probe, trigger-aware, LRP) + pruning |
| **`and` (ours)** | **all eight** |

`python scripts/run_defenses.py --ckpt … ` runs the compatible subset; `--all` forces every
defense, `--only a b c` picks a subset.

### Smoke tests

`pytest -q` exercises the full pipeline (open-set training, the two-factor quadrant, the offset
specificity check, and each defense) on a small synthetic dataset as a functional smoke check. It
verifies the pieces run end to end and the conjunction is installed; it is not a performance
benchmark, and the reported experimental numbers come from the full grid, not these tests.

Two constraints matter: (1) the conjunction needs **p_pos < 0.5** (above it the
backdoor degenerates to face-only); (2) on Rayleigh it also needs enough epochs — the model
learns the easy face→target map first and only *gates on the jammer* later. In **`deny`** mode
the noise-robustness term over-reinforces the trigger→target map, so lower `robust_weight`
(trading some ASR) to keep the conjunction.

## Quickstart (local, CPU, synthetic)

```bash
pip install -e .
# train (defaults: DJSCC, Rayleigh, AND combine, admit mode, synthetic faces)
python scripts/train.py --config config/default.yaml --outdir runs/smoke
# deny (sabotage) mode, lower robust_weight to keep the conjunction:
python scripts/train.py --config config/default.yaml \
  --set attack.target_mode=deny attack.robust_weight=0.1 outdir=runs/smoke_deny
# evaluate: quadrant + SNR/JSR sweeps
python scripts/evaluate.py --ckpt runs/smoke/model.pt
# defenses
python scripts/run_defenses.py --ckpt runs/smoke/model.pt
# or the whole thing:
pytest -q
```

Switch pieces from the CLI:
```bash
python scripts/train.py --config config/dataset/lfw.yaml \
  --set arch.name=swinjscc channel.kind=rayleigh attack.combine=and \
        attack.jam.kind=tone attack.jsr_db=6 outdir=runs/swin_rayleigh_and
```

`attack.combine` ∈ `clean | input_only | channel_only | or | and` selects the single- and
multi-factor model variants so they compare head-to-head.

## Full grid

`experiments/gen_grid.py` writes the experiment list; see `HOW_TO_RUN.md` for the end-to-end
commands. Per **mode** (admit/deny) and **arch**, the grid covers: the combine comparison
(clean / input_only / channel_only / and) at R=1/6, p_pos=0.3; the **poison-rate** ablation
p_pos∈{0.1,0.2,0.3,0.4} (combine=and); the **bandwidth** sweep R∈{1/6,1/12,1/24} (sym 85/43/21);
and the **JSR** sweep {0,−3,−6,−9,−12} dB. Each cell runs train → evaluate → the **compatible**
defenses for that model. Drive the grid with `run_grid.sh` (N-way parallel over the visible GPUs)
or the staged 3-seed driver `scripts/run_staged.sh`, then collect with:

```bash
python scripts/make_tables.py --runs runs --out runs/summary   # summary.csv + summary.md
```

## Layout

```
src/mfbd/
  channel/   AWGN & Rayleigh channel, jamming trigger
  models/    djscc, adjscc, swinjscc, task head, JSCCTaskModel
  data/      face datasets, face-as-trigger multifactor poisoning
  attack/    backdoor training objective (+ noise robustness)
  eval/      quadrant conjunction test, SNR/JSR sweeps
  defenses/  neural_cleanse, strip, fine_pruning, activation_clustering, channel_probe
  engine/    train / evaluate
scripts/     train, evaluate, run_defenses, download_data, make_tables
config/      default.yaml + dataset overlays
```

## Defaults you may want to change (flagged honestly)

- **Task framing:** closed-set identity classification, with the access decision derived
  from an `authorized_ids` set. If you need open-set **verification** (embedding + gallery
  threshold), the head in `models/heads.py` is the place to extend.
- **Attack target:** `attack.target_class` is the adversarial label. Default = impersonation
  (predict an authorized identity → door opens). For the denial/alarm outcome in your
  figure, point `target_class` at a reserved "reject" class.
- **Targets:** `attack.n_target_ids` identities are chosen as triggers; set `target_ids`
  explicitly to pin specific people.
- **Rate:** controlled by `arch.kwargs.latent` (DJSCC/ADJSCC) or `arch.kwargs.dim`
  (SwinJSCC); the realized bandwidth ratio is logged at startup.
