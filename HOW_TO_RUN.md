# HOW TO RUN — full experiment on a multi-GPU machine

This runs the whole experiment (both datasets, both external-jammer modes, all sweeps,
defenses) on a single multi-GPU machine. Steps are ordered so they can be run top to bottom.
The variable step is usually downloading the model weights and datasets, so step 0 checks that
first.

Conventions below: run every command from the repository root in the Python environment created
in step 2. Long jobs are started under `nohup` so they survive a dropped connection.

---

## 0. PRE-FLIGHT

Check the FaceNet teacher weights can be fetched. FaceNet is used only as a *training teacher*;
if this download hangs, nothing else will work either.

```bash
pip install facenet-pytorch
timeout 180 python -c "from facenet_pytorch import InceptionResnetV1; InceptionResnetV1(pretrained='vggface2'); print('TEACHER OK')"
```

* If it prints `TEACHER OK` → continue.
* If it hangs / times out, download the weight file `20180402-114759-vggface2.pt` (the
  InceptionResnetV1 vggface2 checkpoint) on a machine with a better connection and copy it into the
  torch cache so facenet-pytorch finds it offline:

  ```bash
  mkdir -p ~/.cache/torch/checkpoints
  cp 20180402-114759-vggface2.pt ~/.cache/torch/checkpoints/
  ```

  Re-run the `timeout 180 python -c ...` line; it should print `TEACHER OK` instantly.

---

## 1. ENVIRONMENT

```bash
python -m venv ./venv
source ./venv/bin/activate
pip install -r requirements.txt
# facenet-pytorch pins an old Pillow and tries to rebuild it; install it WITHOUT deps
# (torch/vision already satisfy it):
pip install --no-deps facenet-pytorch
python -c "import torch; print('cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"
```

---

## 2. STAGE DATA into `./data/{vggface2,facescrub}`

The pipeline needs raw aligned face images (identity-folder trees), not an embedding cache.
Both datasets are access-gated and must be provided by the user:

* **VGGFace2** → `./data/vggface2/test/<identity>/*.jpg`
  (the config points at `.../vggface2/test`; it keeps the top-200 identities by image count.)
* **FaceScrub** → `./data/facescrub_flat/<identity>/*.jpg`

Sanity check that identities were found:

```bash
ls ./data/vggface2/test | head; ls ./data/vggface2/test | wc -l
```

---

## 3. PRECOMPUTE THE CACHES — once per dataset (GPU). **REQUIRED before the grid.**

This one pass fills both on-disk caches the grid needs, into a per-dataset cache dir (`MFBD_EMB`):
the aligned face images (so MTCNN runs once here, not every epoch) and the FaceNet teacher
embeddings (train split only). With the caches present, training and eval read tensors from disk
and FaceNet is never instantiated again during the grid. Because `data.require_cache` is on, a job
started against a missing cache raises rather than running MTCNN/FaceNet live, so this step is
mandatory.

```bash
# VGGFace2
python scripts/precompute_embeddings.py --config config/dataset/vggface2.yaml \
  --set data.root=./data/vggface2 data.emb_cache_dir=./emb_vggface2

# FaceScrub
python scripts/precompute_embeddings.py --config config/dataset/facescrub.yaml \
  --set data.root=./data/facescrub_flat data.emb_cache_dir=./emb_facescrub
```

Cache keys include the image path, so keep the `data.root` paths stable between this step and the
grid run. If you change `data.img_size` or the alignment settings, re-run this step.

---

## 4. BUILD GRIDS

```bash
# FAST (load-bearing cells, 20 epochs)
python experiments/gen_grid.py config/dataset/vggface2.yaml  --fast
python experiments/gen_grid.py config/dataset/facescrub.yaml --fast

# FULL grid (drop --fast)
python experiments/gen_grid.py config/dataset/vggface2.yaml
python experiments/gen_grid.py config/dataset/facescrub.yaml
```

Only the two external-interferer jammer settings run (independent-naive and independent-robust).
Fast grids are `experiments/grid_<dataset>_fast.txt`; full grids are
`experiments/grid_<dataset>.txt`.

---

## 5. RUN both datasets (N-way parallel over the GPUs)

`run_grid.sh` pins each job to a GPU round-robin. Run two jobs per GPU to keep the GPUs busy:

```bash
MFBD_DATA=./data/vggface2 MFBD_EMB=./emb_vggface2 \
  nohup bash run_grid.sh experiments/grid_vggface2_fast.txt 16 > vgg.log 2>&1 &

MFBD_DATA=./data/facescrub_flat MFBD_EMB=./emb_facescrub \
  nohup bash run_grid.sh experiments/grid_facescrub_fast.txt 16 > fs.log 2>&1 &
```

For the full grids, swap in `grid_vggface2.txt` / `grid_facescrub.txt`. For the staged 3-seed run,
use the driver in the next section.

---

## 5b. Staged 3-seed run

Run the full grid over 3 seeds, one seed at a time, so you can inspect seed 0 before committing to
all three. Do step 3 (precompute) first — all cells and seeds share one cache per dataset. Generate
the per-seed grids:

```bash
python experiments/gen_grid.py config/dataset/vggface2.yaml  --seeds 3
python experiments/gen_grid.py config/dataset/facescrub.yaml --seeds 3
#    -> experiments/grid_{vggface2,facescrub}_s{0,1,2}.txt   (add --fast for the 20-epoch variants)
```

Run seed 0 end to end (both datasets, train+eval+defenses, blocking):

```bash
nohup bash scripts/run_staged.sh 0 > seed0.log 2>&1 &
tail -f seed0.log
```

When it finishes it writes `summary_seed0.md` and does not auto-start the next seed. Inspect it,
then continue:

```bash
nohup bash scripts/run_staged.sh 1 > seed1.log 2>&1 &   # inspect summary_seed1.md
nohup bash scripts/run_staged.sh 2 > seed2.log 2>&1 &   # inspect summary_seed2.md
```

Each seed's leaves live under `runs/<dataset>/<mode>/<jammer>/<tag>_s<seed>/`, so seeds never
clobber each other.

---

## 6. MONITOR

```bash
tail -f vgg.log fs.log            # Ctrl-C to stop tailing (jobs keep running under nohup)
```

The `runs/<dataset>/<mode>/<jammer>/<tag>/` tree fills with `metrics.jsonl`, `results.json` and
`defenses.json` as jobs finish; per-job logs are in `logs/job_<n>.log`.

---

## 7. COLLECT

Aggregate into mean ± 95% CI summary tables:

```bash
python scripts/make_tables.py --runs runs --out runs/summary   # summary.csv + summary.md
```

`runs/summary/summary.csv` has one row per cell with `arch, channel, combine, mode, jsr_db,
TAR/clean, unk_rej, asr, asr_admit, fa_face_only, fa_chan_only, margin` plus defense flags. The
`<jammer>` folder (`indnaive` / `indrobust`) distinguishes the external-jammer settings so the
independent-naive and independent-robust numbers sit side by side.

---

## 8. TIME

* Setup (steps 0–3): dominated by downloading weights + datasets.
* `--fast` grid (both datasets): ~1 hr on an 8-GPU machine.
* Full grid (both datasets): ~2 hr; the staged 3-seed run is ~3–4 hr per seed.
