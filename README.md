# Audio + text fusion for end-of-turn anticipation

Research code for *fixed-horizon end-of-turn anticipation* in spoken dialogue: at every 80 ms frame, predict whether
the user's turn will end within the next `h` ms (here `h = 960`), so that an LLM + TTS pipeline can start
speculatively. It builds on the EPA paper (Udupa, Watanabe, Schwarz, Cernocky, *Endpoint Anticipation for
Low-Latency Spoken Dialogue*, arXiv 2606.13450), whose released audio model and metric code are used unchanged, and
adds a timing-aware text model (T-LM), a fixed-timer baseline, a late-fusion head, and an evaluation of all of them
across horizons and ASR delays on SpokenWOZ with the paper's metrics (MRA, PAR, ERC, HEA) at matched compute (ERC).

**Demo:** <https://hckoseoglu.github.io/eosa-fusion/> (four test turns at a 480 ms horizon).

**Credits.** `run.py`, `infer.py`, `configs/forecasting|data/` and `src/{data,models,training,utils}/` come from the EPA
authors' code (<https://github.com/bloodraven66/EndpointAnticipation>), with our fixes; please cite their paper when you
use them. SpokenWOZ (Si et al., 2023) is licensed CC BY-NC 4.0; the demo clips are short excerpts of it.

**Every table and figure in the research outline is produced by one of the six experiment scripts in
`src/experiments/`** (see [Experiments](#experiments)). Each script starts with a header (what / how / requires /
models / outputs / run) and a `SETTINGS` block whose values can be edited in place or overridden on the command line.

## Repository layout

```
run.py, infer.py            the authors' EPA entry points (exp1 calls run.py)
configs/epa/                our data + inference configs for the authors' pipeline (paths relative to the repo root)
configs/forecasting|data/   the authors' training configs, kept as reference (they point at their cluster)
src/
  data/ models/ training/ utils/   the authors' EPA pipeline (data prep, VAD, Mimi, model, metrics) + our fixes + the dump
  common/      paths, the EPA metric sweep (metrics.py), frame labels, dump readers, plotting style, experiment plumbing
  tlm/         timing-aware text model: data.py (token stream), model.py, train.py, evaluate.py, vad_turns.py
  fusion/      head.py: the late-fusion head F0; features.py + heads.py: the fusion-depth rungs F1 / F2 on exported backbone states (exp7)
  asr/         kyutai_stt.py: Kyutai's streaming recogniser over the user channel (one text token per 80 ms frame); sherpa_transducer.py: the second recogniser (NVIDIA's streaming FastConformer transducer through sherpa-onnx, CPU); align.py: recognised words against the dataset transcript (exp8)
  baselines/   timer.py: the fixed timer
  analysis/    dataset statistics, word-timing statistics
  setup/       prepare_spokenwoz.py (download + layout), setup_epa_checkpoint.py (the authors' checkpoint), setup_streaming_asr.py (the second recogniser's model files, exp8)
  experiments/ exp0 … exp8: ONE ENTRY SCRIPT PER EXPERIMENT, settings at the top
  hpc/         Slurm wrappers that only call the experiment scripts (BOUN HPC), sync_to_cluster.sh
  demo/        build_site.py + site_template/: the static demo page (four test turns at h = 480 ms), see [Demo page](#demo-page)
results/       every reported table, json and figure, one folder per experiment (tracked)
demo/site/     the built demo page (static; src/demo/build_site.py)
data/, output/ datasets / checkpoints / intermediates and model outputs (git-ignored, rebuilt by the scripts)
```

## Setup

Python 3.10+ in a venv; `pip install -r requirements.txt` (torch / torchaudio / torchcodec are pinned as an
ABI-compatible set; `moshi` is the audio transformer backbone, `transformers` serves GPT-2 and Mimi, `silero-vad`
the turn bounds). Run every command from the repository root.
**Python 3.14: upgrade numpy afterwards** (`pip install -U 'numpy>=2.3.1'`, over moshi's `numpy<2.3` pin): numpy < 2.3.1 on
3.14 computes `a - x` in place for function-local arrays above 256 KiB (temporary-elision bug, found 8 Nov 2026 in the
bootstrap CI), so numpy results would be silently wrong; `src/common/envcheck.py` refuses to import under such a numpy.
The cluster (Python 3.10, numpy < 2) is not affected.

```bash
python src/setup/prepare_spokenwoz.py                 # SpokenWOZ test audio + all transcripts from Hugging Face (~2.5 GB)
python src/setup/prepare_spokenwoz.py --train-audio   # + the 10.3 GB train/dev audio (T-LM labels, fusion head training)
```

This lays the data out as `data/SpokenWOZ_full/` (everything) and `data/SpokenWOZ/` (the "pinned 50" view: the
first 50 test dialogues, `results/selected_50_dialogues.txt`, used for quick comparisons). The audio checkpoint
(`viks66/endpoint-anticipation`, h = 960 ms, sha256 `4c1a51e3…`) is fetched by exp1's `checkpoint` stage into
`data/ckpt/<run>/` (`src/setup/setup_epa_checkpoint.py`; pass a local directory instead of the HF id to use a
checkpoint of your own). GPT-2 and Mimi are fetched from Hugging Face on first use. Data elsewhere? Symlink `data/`.

## Running an experiment

```bash
python src/experiments/exp3_timer.py                       # all stages with the settings in the file
python src/experiments/exp2_tlm.py --list                  # show the effective settings
python src/experiments/exp2_tlm.py --stages tables,figures # only these stages
python src/train/tlm.py --stages train --set "DELAYS_MS=[240]" --set "DEVICE='cuda'"   # override settings
```

Two kinds of entry script share this structure: `src/train/` owns the **models** (training, evaluation, probability
dumps, each model's own sweep table), `src/experiments/` owns the **report** (tables and figures built from stored
probabilities and sweeps).

| Script | What | Needs | Main outputs |
|---|---|---|---|
| `src/train/tlm.py` | the T-LM: VAD labels of the train split, one model per (horizon, ASR delay) cell + two ablations at five horizons + one mixed-delay model per horizon (`train_mixed`: every training turn at a delay drawn from the list, evaluated at every constant delay) + one stream-trained model per fusion horizon (`train_stream`: the same recipe on a real streaming recogniser's words of the train split, each at the frame it arrived in; `STREAM_TRAIN`, scored by exp8), seed replicates of any of them (`SEED` = s: the same training with seed s in its own roots `output/tlm_s<s>`, `results/tlm_s<s>`), evaluation (re-sweep from stored probabilities), train/dev probabilities for exp5, float16 packing | exp1, train/dev audio, exp5 `audio_traindev` (for `traindev`), GPU for training | `output/tlm/h<H>/<model>/`, `results/tlm/h<H>/epa_metrics_tlm_*`; `tlm/training_loss_curves.png` (+ the r2 roots): training vs dev loss of every T-LM training, stage `loss_curves` |
| `src/train/audio.py` | horizon-matched audio models: cached Mimi codes, the paper's multi-horizon model (10 heads) + a single-head h = 960 control trained on SpokenWOZ, their dumps per horizon, a table against the released checkpoint | exp1, exp5 `audio_traindev`, train/dev audio, GPU | `output/audio_codes/`, `output/audio_train/`, `results/audio_matched/`; `audio_matched/training_loss_curves.png`: training vs dev loss per epoch of every audio run, stage `loss_curves` |

`--set NAME=VALUE` takes a Python literal (quote it for the shell). Every stage prints the exact command it runs
and where it writes. The settings are the experiment's "macros": delays, horizons, ERC budgets, model names and
paths, eval sets, stage lists.

On the BOUN HPC cluster the jobs in `src/hpc/` run the same scripts (`sbatch src/hpc/<job>.sbatch` from the repo
root, `src/hpc/sync_to_cluster.sh` to push the code); nothing runs there that is not in this repository.

## Experiments

| # | Script | What | Needs | Main outputs (in `results/`) |
|---|---|---|---|---|
| 0 | `exp0_dataset_stats.py` | SpokenWOZ statistics; what the word timestamps are | data; exp1 for `word_timing` | `dataset/spokenwoz_stats.txt`, `dataset/word_timing_stats.txt` |
| 1 | `exp1_audio_epa.py` | the authors' audio model on the pinned 50 and the full test set, with the per-frame dump every later experiment reads | data, GPU (or `--set LIMIT=2` on CPU) | `audio/epa_metrics_audio_{test50,test1000}_h960.*`, `audio/erc_vs_hea.png`, `par_vs_mra.png` |
| 2 | `exp2_tlm.py` | the T-LM grid's tables and figures: HEA at matched ERC per (horizon, delay) cell, the report horizon vs audio, the decomposition per horizon, the worked example | `src/train/tlm.py`, exp1, exp3 | `tlm/tlm_by_horizon_matched_erc.txt`, `tlm/tlm_hea_by_horizon_and_delay.png`, `tlm/tlm_vs_audio_matched_erc_h960.txt`, `tlm/decomposition_matched_erc_h<H>.txt`, `tlm/decomposition_by_horizon.txt`, `tlm/tlm_mixed_vs_constant_delay.txt`, `tlm/tlm_mixed_hea_by_horizon_and_delay.png`, `tlm/*.png`, `tlm/tick_stream_example.txt` |
| 3 | `exp3_timer.py` | the fixed-timer baseline | exp1 | `timers/epa_metrics_timer_fixed_*` |
| 4 | `exp4_horizons.py` | released audio vs matched audio vs timer vs horizon-matched T-LM vs mixed-delay T-LM at every horizon (240 … 2560) on the same turns | exp1, `src/train/{tlm,audio}.py` | `horizons/horizon_compare.{txt,json}`, `horizons/hea_by_horizon*.png` |
| 5 | `exp5_fusion.py` | the audio model over train/dev; the fusion head per (eval set, delay, horizon, filter) with the T-LM of that cell; tables; figures | exp1, exp2 (cells + `traindev`), train/dev audio, GPU for `audio_traindev` | `fusion/h960_<set>/table.txt`, `fusion/horizons_<set>/table.txt`, `fusion/fusion_summary_test1000.txt`, `fusion/*.png`; the same with the mixed-delay T-LM as text input (`TLM_VARIANT="mixed"`) under `fusion_mixed/` |
| 7 | `exp7_fusion_depth.py` | the fusion-depth ladder at 8 (horizon, delay) cells: audio-only / T-LM-only / F0 logit head / F1 representation MLP / F2 window transformer on the frozen matched audio model and the frozen T-LM of the cell; F3s / F3c = the T-LM fine-tuned with the audio state / the Mimi vectors added to its token stream (`early`), the injection-depth sweep (`depth`), the staleness-clock control (`controls`); bootstrap CIs over dialogues; exported backbone states; tables; figures | `src/train/{tlm,audio}.py` (fcall dumps + latents, cached codes, the cells' T-LMs + `merged_frame_probs.pt`), GPU for `export_*` / `heads` / `early` / `depth` / `controls` | `fusion_depth/ladder_table.txt`, `fusion_depth/ladder.json`, `fusion_depth/{ladder_by_horizon,delay_gain,cost,depth,learning_curve,f0_vs_f1}.png`, `fusion_depth/training_curves_{F1,F2,F3s}.png` (loss and dev HEA per epoch / step of every saved run), `fusion_depth/learning_curve_<rung>_h<h>_erc<t>.png` (data-sufficiency figure of one system at one horizon and ERC target; `FOCUS_CURVES`), `fusion_depth/learning_curve_slopes.txt` (HEA change per doubling of the data and a verdict per cell / system / ERC target), `fusion_depth/best_by_horizon.{md,png}` (winner per horizon and ERC target, CI-based ties in bold; systems in `BEST_TABLE_SYSTEMS`), `fusion_depth/best_by_horizon_all.{md,png}` (the same with F3s / F3c), `fusion_depth/comparison_f0_f1_f3.{md,png}` (F0 / F1 / several F3s and F3c configurations at delay 0, winners in bold, a training-state code U / O / S / C after every number and the fix per code; `COMPARISON_SYSTEMS`), `fusion_depth/backbone_learning_curve.{txt,png}` (T-LM and audio-model HEA against their number of training dialogues; `BACKBONE_TLM_DIRS`, `BACKBONE_AUDIO_TAGS`), `fusion_depth/epoch_check.txt` + `fusion_depth/training_curves_epochs_{F3s,F3c}.png` (the F3 rungs retrained with `F3_LONG`, stage `epochs`; since 18 Nov 2026 `F3_RECIPE = "long"` applies `F3_LONG` — cap 15 epochs, constant lr, early stopping — to every F3 fine-tune, keys `_e15`, the 3-epoch rows stay as superseded), `fusion_depth/tlm_init.txt` (F3s / F3c warm-started from the cell's trained T-LM instead of plain GPT-2, stage `tlm_init`, `src.tlm.train --init`: HEA against the from-scratch runs, selected step, steps trained; also two columns of the comparison table; since 20 Nov 2026 also the probe-first warm start of stage `lpft`, `src.tlm.train --probe_steps`: the projection alone trains first, then everything at one rate), `fusion_depth/adapter.txt` (stage `adapter`, `src.tlm.train --freeze_backbone --lora_rank`: the frozen T-LM with the audio projection alone (P) or projection + rank-8 LoRA on the blocks after the injection (PL) at the horizon's depth winner, fitted on the head split like F1, against the T-LM, F1 and the full F3c fine-tune; two more comparison columns), `fusion_depth/loss_curves/<family>.png` + `INDEX.txt` (one plain training-vs-dev loss figure per training family and per T-LM backbone set; stage `records` on the cluster completes the older run records from their training logs first), `fusion_depth/summary_*.png` (the reader's figures), `fusion_depth/summary_headline_by_horizon.{png,txt}` (stage `headline`: HEA by horizon for the report's systems, early fusion at the horizon's depth winner under the long recipe; `HEADLINE_SYSTEMS`), `fusion_depth/backbone_train_vs_test.{txt,json}` (in-sample inflation of the backbones on the head-training split), `fusion_depth/cells/<cell>/*`, `fusion_depth/ladder_table_pass1_aucselect.txt` (first pass, AUC-selected heads, reference), `selected_984_dialogues.txt` |
| 8 | `exp8_streaming_asr.py` | a real streaming recogniser (Kyutai STT, 0.5 s text delay) instead of the dataset transcript: its disagreement with the dataset words, the per-word arrival-delay distribution, the existing T-LMs scored on the measured word stream (dataset words at measured arrivals / the recogniser's own words) with no retraining, and the T-LM trained on the recogniser's stream of the train split (set `traindev` → `src/train/tlm.py --stages train_stream`) scored on the same stream | test audio, exp1, the T-LM checkpoints (`src/train/tlm.py`), GPU for `transcribe` (`src/hpc/exp8_transcribe.sbatch`); for the stream-trained model the train/dev audio and `src/hpc/train_tlm_stream.sbatch` | `streaming_asr/<set>/recogniser_vs_dataset.{txt,json}`, `streaming_asr/<set>/word_delays.csv`, `streaming_asr/<set>/delay_distribution.{txt,png}`, `streaming_asr/<set>/tlm_on_real_stream.txt`, `streaming_asr/<set>/h<H>/epa_metrics_*`, `streaming_asr/<set>/seed<S>/h<H>/epa_metrics_*` and `streaming_asr/<set>/tlm_on_real_stream_seeds.{txt,png}` (the T-LM rows over the training seeds, `SEEDS`) |
| report | `report_figures.py` | the three data figures of the course final report: audio / text / timer by horizon and the text model by ASR delay; audio, text, late and early fusion by horizon; the streaming recogniser's arrival delays and the text model on its words. Reads stored result files only; also writes the development-set check of the early-fusion layer per horizon | exp4, `src/train/tlm.py`, exp7 (`ROUND='r2'`, `headline`), exp8 (`ENGINE='nemo_fc80'`, `seeds`) | `docs/reports/final_report/figures/{single_models,fusion,streaming_asr}.{pdf,txt}`, `figures/layer_choice.txt` |

Order for a full reproduction: `prepare_spokenwoz` → exp1 → exp3 → exp5 `audio_traindev` → `train/tlm.py` (vad; train +
evaluate + traindev + pack for each of the 70 (horizon, delay) cells; ablations ×2 at 5 horizons) → `train/audio.py`
(codes, splits, train ×2, infer, tables) → exp2 → exp4 → exp5 (heads, tables, figures) → exp7 (export_audio; per cell
export_text + heads; tables, figures) → exp0. On the cluster:
`prep_env` → `exp1_audio_epa` → `train_tlm_vad` → `exp5_audio_traindev` → `train_tlm_cells` (`sbatch --array=0-69%4`,
one task per cell) + `train_tlm_ablation` (×10 = NAME × HORIZON_MS, at most 4 container jobs at a time) →
`train_audio_codes` → `train_audio` (RUN=fcall, RUN=fc960) → `train_audio_infer` → `exp5_heads` → `exp7_export` →
`exp7_heads` (`--array=0-7%4`, one task per cell) → `exp7_train` (`STAGE=early` array over the cells, then `STAGE=depth` /
`STAGE=controls`); exp0 / exp2 / exp3 / exp4 and all table/figure stages run on a laptop in minutes from the dumps.

**Clean fusion round (exp7 `ROUND="r2"`, 12 Nov 2026)** — dedicated dialogue sets (`python src/experiments/exp7_fusion_depth.py
--stages splits` → `results/splits/`), backbones retrained on the 3,200 backbone-train dialogues, heads on the 1,000 held-out head
dialogues, F3s on out-of-fold audio states. Cluster chain, every step = one of the scripts above with `--set` overrides
(`EXTRA_SET` of the wrappers):
1. audio model on the backbone split: `RUN=fcall STAGES=splits,train,infer EXTRA_SET="--set SPLIT_NAME='bb3200' --set TRAIN_IDS='results/splits/backbone_train.txt'"
   sbatch src/hpc/train_audio_infer.sbatch`; the same with `SPLIT_NAME='fold_a'` / `'fold_b'` and `TRAIN_IDS=results/splits/fold_{a,b}.txt`.
2. its states: `STAGES=traindev` with `--set LATENT=True --set TRAINDEV_IDS='results/splits/head_all.txt'` for the bb3200 model (heads'
   inputs), `--set LATENT_BLOCK=3 --set LATENT_SPLIT='test1000'` (test, middle block), and for each fold model `--set TRAINDEV_IDS=<the
   other fold>` with `LATENT=True` and again with `LATENT_BLOCK=3` (F3s's out-of-fold training input).
3. T-LMs: `EXTRA_SET="--set HORIZONS_MS=[240,320,480] --set DELAYS_MS=[0,720] --set MODEL_DIR='output/tlm_r2' --set OUT_DIR='results/tlm_r2'
   --set TRAIN_DIALOGUE_IDS='results/splits/backbone_train_plus_dev.txt' --set TRAINDEV_IDS='results/splits/head_all.txt' --set MIXED_DELAYS_MS=[]"
   sbatch --array=0-5%4 src/hpc/train_tlm_cells.sbatch`.
4. fusion: `exp7_heads.sbatch`, `exp7_train.sbatch` (STAGE=early / depth / controls / early_curve) with `EXTRA_SET="--set ROUND='r2'"`, arrays over the
   six cells; `--stages tables,figures,summary --set ROUND='r2'` on a laptop → `results/fusion_depth_r2/`.

### What each experiment does, in one paragraph

**exp1 — audio EPA.** The authors' pipeline re-derives the user-turn bounds with Silero VAD inside each ASR segment,
resamples to 24 kHz, runs Mimi + the two-stream causal transformer over the whole dialogue and writes per-dialogue
`probs` and `aligned_labels`. **The gold end of turn everywhere is the VAD-refined end**, not the last word's
timestamp (the ASR segment end, a median 0.23 s later). The metric sweep (`src/common/metrics.py` →
`src/utils/fc_metrics.py`): 49 thresholds = 0.01–0.04, the paper's 40 points on 0.05–0.7, and 0.75–0.95 (`THR` in
`src/common/metrics.py`; the low four were added on 4 Nov 2026 because a well-calibrated short-horizon model never
exceeds ERC ≈ 18 at 0.05, the high five on 7 Nov because the matched audio model's long-horizon heads stay above 0.7 and
could not be compared at ERC 10), one-frame collar, turns < 1 s not scored;
systems are compared at *matched ERC* (the sweep row whose ERC is closest to 25 / 20 / 10 %). 16 of the 1,000 test
dialogues produce no dump.

**train/tlm and exp2 — T-LM.** `src/tlm/data.py` builds, per user turn, the previous 6 turns as context and the current turn as a
stream on the 80 ms grid: a word arrives in the first frame whose end is ≥ its ASR `EndTime + delay` and carries the
bucket of its lateness; a frame without a word emits one `<tick>` carrying the bucket of "time since the newest
received word ended" (buckets 80 ms wide, capped at 40; `NONE` before the first word; `N/A` on context). The model
adds a learned 43 × 768 bucket embedding to GPT-2's token embeddings and puts a dropout + linear head on every
position; the label is 1 on the last h/80 frames of the VAD-refined turn. Training: train split 4,200 dialogues
(42,829 turns ≥ 2 s), dev 500 for early stopping on frame AUC, 3 epochs, batch 32, lr 3e-5 (head 1e-3), one seed,
**one model per (horizon, constant ASR delay) cell** — 10 horizons (240 … 2560 ms) × 7 delays (0 … 1920 ms) = 70
models with the identical recipe, only the label window differs. Evaluation: one probability per frame (the last
decision in a frame wins), same sweep as the audio model, at the model's own horizon; the `traindev` stage runs
each model over the train/dev dialogues for the fusion head. Ablations (d = 0, at h = 240 / 480 / 960 / 1600 / 2560):
`ctxticks` drops the current turn's words, `ticksonly` additionally the context. Checkpoints are stored in float16
after evaluation (`pack`). The `evaluate` stage re-sweeps a model's stored `frame_probs.pt` when it exists
(`REUSE_PROBS`, no GPU needed, e.g. after a change of the threshold grid); those float16 probabilities move a table
cell by at most 0.1 point against the original float32 sweep.

**exp3 — timer.** Score = time since the user turn started / 8 s, so the threshold sweep is a sweep over τ; scored
by the same code as the models at every EPA horizon (the pinned 50 at the ablation horizons, for exp2's decomposition
tables). Its HEA at horizon h is the share of scored turns longer than τ + h − 80 ms.

**exp4 — horizons.** Per horizon, the exp1 audio dump and the probabilities of the T-LM trained for that horizon
(d = 0) are scored with its label window on the same 984 dialogues. The T-LM side is horizon-matched; the audio
model is the h = 960 checkpoint everywhere (no other checkpoint was released), so its other horizons are diagnostic.

**exp5 — fusion.** `src/fusion/head.py` fits a logistic regression over `[audio logit, T-LM logit, their product]`
per frame on the SpokenWOZ train split (dev split for validation) and scores it on the eval set; "audio only" and
"T-LM only" re-scored from the same inputs must reproduce their own tables. The T-LM of a cell is the one trained
for that horizon and delay (`src/train/tlm.py`); the audio input is the matched audio model's head for that horizon
(`src/train/audio.py`, its `traindev` stage supplies the train/dev probabilities from the cached codes). The tables
made with the released h = 960 checkpoint as the audio input (the setup until 7 Nov 2026) are kept next to the live
ones as `*_released960.txt`. The reported eval set is the full test set (`h960_test1000`, `horizons_test1000`); the
pinned-50 results are kept alongside. Since 8 Nov 2026 every F0 table also stores its per-turn outcomes
(`output/per_turn/...npz`) and its summary carries a 95 % bootstrap CI of HEA over dialogues (`bootstrap_matched`).

**exp7 — fusion depth**. How deep should audio and text be joined?  At 8 cells
(h ∈ {240, 480, 960, 1600} × d ∈ {0, 720} ms) the ladder audio-only → T-LM-only → F0 (the exp5 logit head) → F1 (MLP over
the two backbones' final states, `[1024 ; 768]`, the two logits into the last layer) → F2 (a 2-layer transformer over the
last 2 s of both state sequences) is scored on the same 984 test dialogues (`results/selected_984_dialogues.txt`, pinned
by `export_audio`), fitted on the train split with early stopping on dev, 3 seeds, with bootstrap CIs over dialogues.
In plain words: F0 sees only the two models' verdicts per frame and learns three weights (trust audio, trust text, bonus when
both agree). F1 sees what the two models know at that instant, their last internal representations (1024 and 768 numbers),
joined and passed through a small two-layer network, with the two verdicts fed into its last layer so it can fall back to
F0. F2 sees the recent history of both: the last 25 frames (2 s) of both representation sequences as 50 tagged tokens that a
small two-layer transformer lets attend to each other, read out at the current audio and text tokens plus the two verdicts.
Both backbones stay frozen; their states come from `src.tlm.evaluate --states_dir` (768-d at every decision frame) and
from the audio dumps' `latent` (`src/train/audio.py traindev --set LATENT=True` for train/dev). `src/fusion/features.py`
loads one dialogue at a time (the train split is ~30 GB of states), `src/fusion/heads.py` holds the rungs and the loop.
The early-fusion rungs fine-tune the T-LM itself with a per-token audio vector (`src/tlm/audio_input.py`; `src.tlm.train
--audio state|mimi --inject_block L`): a zero-initialised projection of the frozen audio model's 1024-d state (F3s) or of the
Mimi codec's two 512-d channel vectors (F3c) at the token's delivery frame is added once to GPT-2's residual stream, at the
input embeddings (L = 0, the ladder rung) or after block L (the depth sweep, L ∈ {0, 6, 12}; L = 12 is the fine-tuned F1
control); context-turn tokens get no audio. The staleness-clock control (`--no_staleness`) is the plain T-LM with every
bucket set to NA. Every fine-tuned checkpoint is evaluated on the 984, packed to float16 and scored with the same sweep and CIs.

**exp8 — a real streaming recogniser**. The dataset transcript is an offline
recogniser's output with interpolated word times, delivered at one constant delay; exp8 replaces it by what a live system
gets. `src/asr/kyutai_stt.py` runs Kyutai's streaming recogniser (`kyutai/stt-1b-en_fr-candle`, text 0.5 s behind the
audio) over the user channel, frame by frame on the dialogue's own 80 ms grid and without any turn bound, and stores one
text token per frame (plus the model's own end-of-turn head outputs). `src/asr/align.py` pairs its words with the
dataset's user words (edit distance, time-gated). A word *arrives* at the end of the frame in which the recogniser has
shown it complete. From that: the disagreement with the dataset transcript, the per-word arrival delay (csv + quantiles +
histogram; the last word of a turn apart), and two measured word streams for the T-LM (`src.tlm.evaluate --stream`,
`build_examples(stream=...)`): the dataset words at measured arrivals (timing only) and the recogniser's own words
(timing + errors). Turns, frames and labels stay the dataset's. The recogniser needs a GPU (`src/hpc/exp8_transcribe.sbatch`):
a laptop CPU runs at 0.2-0.4x real time and Apple's GPU gives a wrong stream. `--set SMOKE=True` runs 4 dialogues end to end.
First run, 13 Dec 2026 (`results/streaming_asr/test984/`, recogniser on the cluster A40, bfloat16, batch 32): a word arrives a
median 594 ms after its dataset end time (5-95 %: 40-1,472 ms) and the last word of a turn a median 608 ms after the acoustic
turn end (before it in 0.8 % of the turns); the unchanged d480 T-LM scores 53.0 / 48.9 / 44.8 / 40.3 on the recogniser's words
against 56.2 / 52.7 / 47.5 / 42.8 on the dataset words at a constant 480 ms (HEA at ERC 15, 240-640 ms). Caveat: on spelled names
and dictated numbers the recogniser falls into a repetition loop that lasts to the end of the recording in 131 of the 984
dialogues (5.0 % of the dataset words lie inside one; `align` flags them, `LOOP_FRAMES`, and the delay statistics and the T-LM
tables are given with and without the flagged part), which makes the overall disagreement
rate 59.6 % (median per dialogue 23.1 %, 26.9 % in the dialogues without a loop) and inflates the mean / sd rows of the delay table;
the greedy stream also changes with the batch composition.
Stages `noloop` and `figure` give the same comparison on the 853 dialogues without a loop and draw it
(`tlm_on_real_stream_noloop.{txt,png}`, `..._figure.txt` = the plotted values, HEA at the exact ERC): there the d480 T-LM loses
2.5 / 2.0 / 1.9 / 2.5 points at ERC 15 (240-640 ms), most of it from the arrival times, 0.5-0.8 from the recogniser's word errors.
Variants under test: `RESET='system_turn'` restarts the recogniser's language model 1 s into every system turn (the remedy its
maintainers suggest), `LOOP_GUARD=25` restarts a stream after more than 25 text pieces in a row (ours); a variant writes to
`output/asr/kyutai_stt1b<suffix>/` and `results/streaming_asr<suffix>/` (suffix `_turnreset`, `_guard25` or both).
Chosen for now (Hikmet, 13 Dec 2026, from a 3-dialogue laptop check; the 984-dialogue variant tables are pending): the loop guard.
*The stream-trained T-LM* ("version 2", landed 14 Dec 2026: `results/streaming_asr_guard25/test984/`, loss figure
`results/tlm/training_loss_curves_stream.png`): the recogniser with the loop guard also hears the
4,200 train + 500 dev dialogues (exp8 set `traindev`: stages `transcribe,align,delays,streams`), and `src/train/tlm.py --stages
train_stream` trains one T-LM per horizon (240-640 ms) on that stream with the cells' recipe, dialogues, turns and labels: the words
are the recogniser's, each delivered at the frame it arrived in, the staleness clock counts from the recogniser's own word start, and
no delay parameter is left (`output/tlm/h<H>/asr_guard25`). exp8 `tlm / tables / noloop / figure` then add its row: that model on the
recogniser's words of the test set, next to the unchanged d480 on the same words and on the dataset transcript. Cluster order:
`exp8_transcribe.sbatch` (traindev) → `train_tlm_stream.sbatch` → `exp8_transcribe.sbatch` with `STAGES=tlm,tables,noloop,figure`.
*A second recogniser* (landed 15 Dec 2026, `results/streaming_asr_nemo_fc480/test984/`: no loops, disagreement 23.3 %; its
stream-trained T-LM scores 58.5 / 55.7 / 50.1 / 45.1 and the timing control 58.5 / 55.2 / 49.2 / 44.3 against 55.6 / 52.9 / 48.1 / 43.7
for d480 on the dataset transcript, HEA at ERC 15, so the gain of training on a real stream is not Kyutai's, only smaller here): `--set "ENGINE='nemo_fc480'"` (or `nemo_fc80`, `nemo_fc1040`) runs
the same experiment on NVIDIA's cache-aware streaming FastConformer with a transducer decoder (114 M parameters, trained on
telephone speech among others, look-ahead 80 / 480 / 1040 ms), the usual academic streaming design and a different mechanism from
Kyutai's delayed text stream: it writes its words chunk by chunk and keeps no long text history. `src/setup/setup_streaming_asr.py`
fetches the ONNX export (450 MB per look-ahead, sha256 checked), `src/asr/sherpa_transducer.py` feeds it 80 ms steps on the same
frame grid through the `sherpa-onnx` runtime (CPU, no torch), and every later stage is unchanged. Results:
`results/streaming_asr_<ENGINE>/<set>/`; cluster, one job after the other: `src/hpc/exp8_asr_cpu.sbatch` (CPU stages, test984 +
traindev), `train_tlm_stream.sbatch` with `STREAM_NAMES=['asr_nemo_fc480','timing_nemo_fc480']`, then `exp8_transcribe.sbatch` with
`STAGES=tlm,tables,noloop,figure` and `--set ENGINE=...` (the exact commands are in the experiment script's header). *The 80 ms look-ahead* (landed 16 Dec 2026,
`results/streaming_asr_nemo_fc80/test984/`: no loops, disagreement 23.9 %, a word a median 270 ms after the dataset's word end against
503 ms at 480 ms look-ahead; its tables read the d240 cell, the one next to its measured delay): the stream-trained T-LM scores 62.5 /
59.5 / 52.8 / 46.9 and the timing control 62.7 / 59.9 / 53.0 / 47.0 against 58.0 / 55.6 / 50.0 / 44.6 for d240 on the dataset transcript
(HEA at ERC 15), the best text model of the three streams and level with the simulated zero-delay cell of `results/tlm/` (a
comparison across two tables on 16 Dec; d0 is a row of this engine's tables since 17 Dec, see the three-seed result below). The question the second
recogniser answers: is the gain of the stream-trained T-LM specific to Kyutai's model? (No: it holds at both look-aheads.)
*Three seeds* (landed 17 Dec 2026; every number above is seed 0): the six stream-trained T-LMs and the cells d0 / d240 / d480
are trained twice more at the four horizons (`src/train/tlm.py --set SEED=1` / `2`: one array task per model, roots `output/tlm_s<s>`,
`results/tlm_s<s>` with their own loss figures), exp8 `tlm` scores them into `<set>/seed<s>/` and stage `seeds` writes
`tlm_on_real_stream_seeds.{txt,png}` per recogniser: mean and sd over the seeds, every difference with its smallest and largest
value over the seed pairs. Commands: the RUN blocks of `src/train/tlm.py` and `src/experiments/exp8_streaming_asr.py`.
Result (HEA at exactly ERC 15 at 240 / 320 / 480 / 640 ms, mean of three seeds, sd 0.0-0.6 in every cell; 984 test dialogues):

| stream | stream-trained T-LM | timing control | cell next to its delay, dataset transcript | gain of the stream-trained T-LM [range over the 9 seed pairs] |
|---|---|---|---|---|
| Kyutai STT, loop guard 25 | 59.9 / 56.4 / 50.1 / 44.4 | 59.4 / 56.0 / 50.3 / 44.5 | d480: 55.2 / 52.7 / 48.0 / 43.6 | +4.7 [+3.9, +5.5] / +3.7 [+3.2, +4.5] / +2.1 [+1.9, +2.3] / +0.8 [+0.1, +1.7] |
| FastConformer, 480 ms look-ahead | 58.5 / 55.5 / 49.8 / 44.8 | 57.9 / 54.9 / 48.9 / 44.1 | d480: 55.2 / 52.7 / 48.0 / 43.6 | +3.2 [+2.6, +3.9] / +2.7 [+2.4, +3.3] / +1.7 [+1.3, +2.2] / +1.2 [+0.6, +2.0] |
| FastConformer, 80 ms look-ahead | 62.7 / 59.7 / 52.9 / 46.8 | 62.2 / 59.5 / 52.8 / 47.1 | d240: 57.9 / 55.3 / 49.8 / 44.9 | +4.9 [+4.5, +5.3] / +4.3 [+3.9, +4.7] / +3.1 [+2.7, +3.7] / +1.9 [+1.2, +2.5] |

Every seed-0 conclusion holds: the gain of training on the real stream is positive for every seed pair on every stream; the timing
control equals the recogniser-word model on Kyutai and on the 80 ms stream (within +-0.5, range includes 0) and is 0.5-0.9 under it
on the 480 ms stream. With d0 in the 80 ms table, the 80 ms model is ABOVE the simulated zero-delay cell (61.0 / 57.9 / 52.2 / 46.7)
at 240-320 ms: +1.7 [+1.3, +2.2] / +1.7 [+1.2, +2.2] / +0.7 [-0.0, +1.6] / +0.0 [-0.8, +0.7] at ERC 15, +2.6 / +2.5 / +1.0 / +0.2 at ERC
10, level (0.0-0.3) at ERC 25. The seeds tables read HEA at exactly the ERC target (like the figure's txt); the closest-row tables
`tlm_on_real_stream.txt` can differ from them by 1-2 HEA. Loss figures of the replicates: `results/tlm_s1/`, `results/tlm_s2/`.
*The timing control* (`timing_guard25`, landed 14 Dec 2026: it scores like version 2, 60.0 / 56.4 / 50.6 / 44.6 against 60.4 / 56.9 /
50.0 / 44.4 and 55.6 / 52.9 / 48.1 / 43.7 for d480 on the dataset transcript, HEA at ERC 15, so version 2's gain is the real word
timing, not the recogniser's words): the same training on the DATASET words placed at the
recogniser's arrival times (exp8's `stream_timing.json`; the staleness clock counts from the arrival, nothing of the dataset's word
times is given), scored on the same stream of the test set as one more row and one more figure line. It separates the two things
version 2 changed at once, the words and their timing (`EXTRA_SET="--set STREAM_NAMES=['timing_guard25']" sbatch
src/hpc/train_tlm_stream.sbatch`, then the same scoring job).

**train/audio — horizon-matched audio models.** The authors' training recipe and config (`configs/epa/train_audio.yaml` =
`configs/forecasting/mimi/fcall_*`: 6-layer two-stream transformer, 40 s random windows, frame BCE with their weights,
50 epochs, batch 8, lr 3e-4, early stopping on validation accuracy) on the SpokenWOZ train split only (the released
checkpoint also saw Switchboard). Two runs: `fcall` = one model with one head per horizon of the experiments (the
paper's multi-horizon model, extended with 240 and 480 ms), `fc960` = a single head at 960 ms as the control against the
released checkpoint. The frozen Mimi encoder runs once per dialogue (`src/data/mimi_codes.py`, the 8 code streams cached
under `output/audio_codes/`); the loader slices the window's frames and the model only decodes the codes — the same
embeddings as the encoder path (checked bit-exact), with the dialogue's left context that inference also has (the
authors' windows started cold at a turn start, which changed 43 % of the training frames' codes). Inference runs on
audio with the pipeline's dump (one probability column per head), slimmed per horizon into the one-column dumps exp4 /
exp5 read; the pipeline takes the data paths from the yaml beside the checkpoint, so `infer` builds one checkpoint
folder per eval set.

## Demo page

`src/demo/build_site.py` builds a static web page (`demo/site/`: HTML + CSS + JS, four short mp3 clips, `data.js`; no server
and no build tool needed to view it) that shows four test turns at h = 480 ms with the report's models: an audio-wins turn, a
text-wins turn, a turn where early fusion fixes both single models, and one turn read by the text model at 0 and 480 ms ASR
delay. Per turn: the audio with a cursor (click the figure to play from that point), the user / system waveform, the words in the
frame they reach the text model, and each model's probability per frame with its threshold at ERC 15, the last 480 ms of the turn
and the first fire with its outcome.
The four turns are four tabs; words that reach the text model only after the turn has ended are drawn after it, marked too late. It reads stored per-frame test probabilities only (exp7 r2: audio model `fcall_bb3200`, text model of cell h480_d0, early fusion
`f3c_L6_e15_s0`; `src/train/tlm.py`: h480/d0 and h480/d480), the cached codec codes and the test audio.

```bash
python src/demo/build_site.py                                  # check, candidates, clips, data, site (~5 min)
python src/demo/build_site.py --stages clips,data,site         # after changing EXAMPLES (the turn shown per type)
python -m http.server -d demo/site 8000                        # then http://localhost:8000 (or open demo/site/index.html)
```

`check` recomputes HEA at ERC 15 from the files the page uses against the report (`results/demo/sanity_check.txt`, thresholds
in `results/demo/thresholds.json`); `candidates` ranks the turns per example type and lists the top ones with transcripts, the
turn shown and why (`results/demo/selection.txt`). The page template is `src/demo/site_template/`.

## Reproducibility notes

* The stored audio tables come from the cluster (A40, torch 2.4.1 cu121). The same checkpoint on CPU / MPS or
  another torch gives probabilities that differ in the third decimal, which can move a matched-ERC cell by up to
  ~2 points; the T-LM evaluates to the identical table across devices. Report the device when comparing.
* Thresholds / τ are chosen on the test set at the ERC target, as in the paper.
* T-LM checkpoints under `output/tlm/h<H>/<model>/best` are stored in float16 (`exp2 --stages pack`, to fit 72
  checkpoints into the cluster quota). Every stored probability was computed from the float32 weights before
  packing; re-evaluating a packed checkpoint moves probabilities by at most ~1e-3 (3rd decimal, like a device change).
  Since 4 Nov 2026 the T-LM tables are swept from the stored float16 probabilities (exp2 `REUSE_PROBS`), ≤ 0.1 point
  from the float32 sweep.
* All learned models are single-seed; differences below ~2–3 HEA points are within noise on the pinned 50, ~1 point
  on the full test set.
* SpokenWOZ word timestamps are interpolated inside ASR segments, so the text stream never shows a pause inside a
  turn; the T-LM results are conditional on this (`results/dataset/word_timing_stats.txt`).
* Tag `pre-cleanup` holds the repository before the October 2026 restructuring.
