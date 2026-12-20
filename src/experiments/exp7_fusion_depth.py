"""exp7 -- the fusion-depth ladder: F0 (logit head) / F1 (representation MLP) / F2 (fusion transformer over a 2 s window) on
the FROZEN matched audio model (train/audio run fcall, head of the cell's horizon) and the FROZEN T-LM trained at the
cell's (horizon, ASR delay); every rung on the same 984 test dialogues, the same train / dev split and the same metric
sweep, with bootstrap confidence intervals over dialogues.  Plan and hypotheses: docs/notes/fusion_depth_plan.md
(sections 4 - 7); the early-fusion rungs F3s / F3c get their own stages later.

STAGES
  splits   (CPU, once)  results/splits/: the clean round's dialogue sets carved out of the SpokenWOZ train split with a seeded
           shuffle -- backbone_train (3,200: audio model + T-LMs), fold_a / fold_b (its halves: the out-of-fold audio models),
           head_fit (800) + head_stop (200: the heads' fitting and stopping sets); dev (500) stays the backbones' early-stopping
           set, test (984) untouched.  Deterministic (SPLIT_SEED); the files are the record
  export_audio  (GPU, once)  pins TEST_IDS (the 984 test dialogues with an audio dump); the audio model's 1024-d pre-head
           state of every train/dev frame (src/train/audio.py --stages traindev --set LATENT=True, ~19 GB; the test states are
           in the full test dump already)
  export_text   (GPU, per cell)  the T-LM's 768-d state at every decision frame of the test and the train/dev dialogues
           (src.tlm.evaluate --states_dir) -> CELL_DIR/<cell>/states_{test,traindev}/ (~17 GB per cell)
  heads    (GPU, per cell)  F0 + audio-only + T-LM-only through src.fusion.head (exp5's head on the same inputs), then
           F1 / F2 x SEEDS through src.fusion.heads (fit on TRAIN_IDS, early stopping on DEV_IDS, sweep on TEST_IDS);
           tables, per-turn outcomes and CIs per run -> CELL_DIR/<cell>/, copies of the tables -> OUT_DIR/cells/<cell>/;
           the cell's text states are deleted afterwards unless KEEP_STATES
  early    (GPU, per cell)  the early-fusion rungs, one fine-tune of the T-LM each (src.tlm.train --audio): F3s = the frozen
           audio model's state added to GPT-2's input embeddings (INJECT_BLOCK), F3c = the Mimi codec vectors added there;
           evaluate on TEST_IDS (src.tlm.evaluate --audio_dirs), pack the checkpoint, score with CIs -> run_<tag>.json
  depth    (GPU, per DEPTH_CELLS cell)  F3s with the audio injected at block L in DEPTH_BLOCKS from audio block A in
           DEPTH_AUDIO_BLOCKS (the Nagrani-style sweep; L = 12 = the fine-tuned F1 control); reuses the `early` run at L = 0
  early_curve (GPU, per EARLY_CURVE_CELLS cell)  F3s data-sufficiency check: the `early` F3s fine-tune repeated on the first
           N of a seeded shuffle of backbone_train for N in EARLY_CURVE_N (ids: results/splits/backbone_train_n<N>_plus_dev.txt),
           rows F3s_n<N> next to the full-set `early` run in learning_curve.{txt,png}
  epochs   (GPU, per EPOCHS_CELLS cell)  epoch check: the `early` F3s / F3c fine-tunes repeated with F3_LONG (dev check every half epoch,
           early stopping, constant learning rate), rows F3s_e<E> / F3c_e<E> -> epoch_check.txt, training_curves_epochs_{F3s,F3c}.png.
           Since 18 Nov 2026 F3_RECIPE = "long" makes EVERY F3 fine-tune (early, depth, early_curve) use F3_LONG (cap 15 epochs): their
           tags / keys carry _e15 and the tables resolve the main F3 rows to them; the 3-epoch rows stay as "(superseded)"
  records  (CPU, cluster)  completes the run_<tag>.json records of the fine-tuned T-LMs with their training log (training loss every 50
           steps, steps per epoch, planned steps, stop reason; records written before 14 Nov 2026 lack them) and copies the T-LM
           backbones' train_log.jsonl + best_val.json next to their tables (BACKBONE_TLM_OUT -> BACKBONE_TLM_DIRS), so that `figures`
           can draw the loss curves of every training from results/ alone
  controls (GPU, per CONTROL_CELLS cell)  the T-LM without the staleness clock (src.tlm.train --no_staleness)
  export_fold (GPU, once)  the state-source ablation's extra audio states from the cached codes: the fold model's block-A states of dev + test,
           the bb3200 model's block-A states of its own training dialogues (STATE_SOURCE_FOLD, STATE_SOURCE_LA)
  state_source (GPU, per STATE_SOURCE_CELLS cell)  F3s at STATE_SOURCE_LA with the training / dev / test states from different audio models
           (STATE_SOURCE_ARMS: in-sample bb3200 states; the regular fold setup on 1,600 dialogues; one fold model everywhere) -> state_source.txt
  tlm_init (GPU, per TLM_INIT_CELLS cell)  F3s / F3c (TLM_INIT_KINDS at TLM_INIT_CONFIGS) warm-started from the cell's trained T-LM
           (src.tlm.train --init: every weight but the zero audio projection; a dev check at step 0) instead of plain GPT-2 -> tlm_init.txt
  lpft     (GPU, per TLM_INIT_CELLS cell)  the fair warm start (LPFT): F3c L0 from the cell's T-LM with a projection-only probe first, then
           everything at one rate (src.tlm.train --probe_steps; Kumar et al. 2022) -> rows F3c_lpft_e15 in tlm_init.txt
  adapter  (GPU, per ADAPTER_CELLS cell)  the frozen T-LM with an audio adapter at the horizon's injection block (ADAPTER_BLOCK): P = the
           projection alone, PL = projection + LoRA on the blocks after it (src.tlm.train --freeze_backbone --lora_rank), fitted on the head
           split like F1 (ADAPTER_VARIANTS, ADAPTER_RECIPE) -> adapter.txt
  insample (CPU)  backbone_train_vs_test.txt: each backbone's HEA at matched ERC on its own training dialogues vs the dev split vs
           the test set (d = 0): how inflated the inputs are that the heads learn from (both backbones were trained on the
           head-training split)
  tables   (CPU)  OUT_DIR/ladder_table.txt + ladder.json: per cell, rows audio-only / T-LM-only / F0 / F1 / F2 / F3s / F3c with HEA
           [95 % CI], MRA, PAR at the matched ERC_TARGETS, parameters, seeds; summary matrices
  summary  (CPU)  the reader's figures (results/fusion_depth/summary_*.png, explained in docs/notes/fusion_depth_results.md):
           single streams vs horizon, best system per cell, gain over the best single stream per rung and cell, the heads
           fitted on the train split vs the dev split, the backbones' in-sample inflation
  figures  (CPU)  ladder_by_horizon.png (HEA at ERC 25 vs rung, one line per horizon, d = 0 | d = 720),
           delay_gain.png (F1 - F0 and F2 - F1 per horizon at both delays), cost.png (gain over the best single stream vs parameters),
           depth.png (HEA vs injection block L at the depth cells, one line per audio block A)

OUTPUTS  results/fusion_depth/{ladder_table.txt, ladder.json, ladder_by_horizon.png, delay_gain.png, cost.png, depth.png, learning_curve.{txt,png},
         training_curves_{F1,F2,F3s}.png (loss / dev HEA per epoch or step of every run), learning_curve_<rung>_h<h>_erc<t>.png (FOCUS_CURVES:
         the data-sufficiency figure of one system at one horizon and ERC target), learning_curve_slopes.txt (HEA change per doubling of the
         data + verdict for every cell / system / ERC target), best_by_horizon.md (winner per horizon, CI-based ties in bold; best_by_horizon_all.md adds F3s / F3c),
         state_source.txt (the F3s state-source ablation: in-sample vs out-of-fold vs one-model-everywhere states), tlm_init.txt (F3 warm-started
         from the cell's T-LM vs from plain GPT-2, plain and with the projection probe first: HEA, selected step, steps trained), adapter.txt (the
         frozen T-LM + audio adapter, P / PL, against the T-LM, F1 and the full F3c fine-tune at the same block), comparison_f0_f1_f3.{md,png} (F0 / F1 / several F3s + F3c configurations side by side at delay 0, winners in bold, a training-state code
         U / O / S / C after every number with the fix per code; COMPARISON_SYSTEMS), backbone_learning_curve.{txt,png} (T-LM and audio model HEA vs their number of training dialogues),
         epoch_check.txt (3-epoch vs F3_LONG F3 runs: test HEA, steps trained, stop reason, dev-HEA drops = instability),
         training_curves_epochs_{F3s,F3c}.png (training / dev loss and dev HEA per step of the 3-epoch and the long runs),
         loss_curves/<family>.png + loss_curves/INDEX.txt (ONE plain figure per training family = run tag without its seed, and tlm_n<N>.png
         for the T-LM backbones: training loss solid vs dev loss dashed per cell and seed, dot = selected checkpoint, dotted = epochs),
         f0_vs_f1.png (the two heads vs the single streams),
         backbone_train_vs_test.{txt,json}, summary_{single_streams,best_system,gain_heatmap,fit_split,insample,systems_by_horizon,f3_vs_heads}.png, summary_best_system.txt,
         summary_headline_by_horizon.{png,txt} (stage headline: HEA by horizon for the report's systems, HEADLINE_SYSTEMS, early fusion at the
         horizon's depth winner under the long recipe -- the reportable version of summary_systems_by_horizon.png), cells/<cell>/*}
         (per cell: the sweep tables of every system, summary.json = F0 / audio / T-LM, run_<tag>.json = one record per F1 / F2 run);
         ladder_table_pass1_aucselect.txt / ladder_pass1_aucselect.json = the first pass (8 Nov 2026, F1 / F2 selected on dev AUC), kept for reference

    python src/experiments/exp7_fusion_depth.py --list
    python src/experiments/exp7_fusion_depth.py --set SMOKE=True                       # laptop: 50 pinned dialogues, 1 epoch, CPU/MPS
    sbatch src/hpc/exp7_export.sbatch                                                 # cluster: export_audio (once)
    CELL=4 sbatch src/hpc/exp7_heads.sbatch                                           # cluster: export_text + heads of one cell
    python src/experiments/exp7_fusion_depth.py --stages tables,figures               # after pulling results/fusion_depth/cells
    SCRIPT=src/experiments/exp7_fusion_depth.py STAGES=records sbatch src/hpc/cpu_stage.sbatch   # cluster, CPU: complete the run records from the logs
"""
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.common.experiment import last_run, run, settings, stage  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["splits", "export_audio", "export_text", "heads", "early", "depth", "early_curve", "controls", "epochs", "export_fold", "state_source", "tlm_init", "lpft", "adapter", "records", "insample", "tables", "figures", "summary", "headline"]
CELLS = [
    (240, 0), (240, 720),
    (480, 0), (480, 720),
    (960, 0), (960, 720),
    (1600, 0), (1600, 720),
]  # (horizon ms, ASR delay ms): the plan's 8 cells (section 5)
RUNGS = ["F1", "F2"]  # trained here; audio-only, T-LM-only and F0 come from src.fusion.head on the same inputs
SEEDS = [0, 1, 2]  # of F1 / F2 (initialisation + frame order); the table reports mean and spread over seeds
SELECT = "hea"  # model selection / early stopping of F1 / F2 on the dev set: "hea" = mean HEA at the matched ERC_TARGETS (the
# reported metric) or "auc" = frame AUC; the model the OTHER criterion picks is scored as well (control rows "<rung>_<criterion>").
# 8 Nov 2026: the F0 head raised the frame AUC while losing HEA at matched ERC, so the criterion is a knob, not a given
K = 25  # F2: frames per stream in the window (25 = 2 s)
WIDTH = 256  # hidden width of F1, model width of F2
LAYERS = 2  # F2 transformer layers
DROPOUT = 0.1
EPOCHS = 10  # upper bound; early stopping on the dev frame AUC
PATIENCE = 2  # epochs without a dev improvement before stopping
LR = 1e-3
WEIGHT_DECAY = 0.01
BATCH_FRAMES = 1024  # frames per optimiser step
DIALOGUES_PER_STEP = 8  # dialogues loaded together (their masked frames are shuffled into BATCH_FRAMES minibatches)
TRAIN_MIN_TURN_S = 2.0  # the heads are fitted on frames of user turns at least this long (EPA masks turns < 2 s)
EARLY_KINDS = ["state", "mimi"]  # early: F3s (audio model's state) and F3c (Mimi vectors) as the per-token audio input of the T-LM
EARLY_SEEDS = {(480, 0): [0, 1, 2]}  # seeds per cell of the early rungs; other cells: [0] (plan section 5)
INJECT_BLOCK = 0  # early: GPT-2 block that receives the audio (0 = input embeddings)
DEPTH_CELLS = [(240, 0), (480, 720)]  # depth sweep: audio leads / level with a long delay
DEPTH_BLOCKS = [0, 6, 12]  # injection blocks L of the sweep (12 = after the last block: the fine-tuned F1 control)
DEPTH_AUDIO_BLOCKS = [6]  # audio blocks A: 6 = the final state (the heads' input); 3 = a middle block (export_audio with AUDIO_BLOCKS_EXPORT)
AUDIO_BLOCKS_EXPORT = []  # export_audio: also write the block-A states of train/dev and test for these A (train/audio LATENT_BLOCK), ~22 GB each
DEPTH_SEEDS = {6: [0, 1, 2], 3: [0]}  # seeds per audio block
CONTROL_CELLS = [(240, 0), (240, 720)]  # controls: the T-LM without the staleness clock
CKPT_DTYPE = "float16"  # early / depth / controls: the fine-tuned checkpoints are packed to this dtype after evaluation (250 MB each)
HEAD_SPLIT = "dev"  # heads: "dev" = F0 / F1 / F2 fitted on the first 400 dev dialogues, early stopping on the last 100 -- the protocol
# since 11 Nov 2026 (Hikmet): the dev split is held out from both backbones' training (their early-stopping set only).  "train" =
# fitted on the train split (plan decision D3): the backbones' outputs there are in-sample (stage `insample` measures the inflation:
# audio +4...+9 HEA), which made every head over-trust audio.  Runs are keyed F0/F1/F2 (train fit) and F0_devfit/... (dev fit); the
# tables show the HEAD_SPLIT fit as the main rows and the other as "(superseded)" / "(control)" rows
F1_INIT_F0 = False  # heads: start F1 exactly as the cell's fitted F0 (its 4 weights on a logit path incl. the product; hidden path zero-
# initialised) -- the control that F1 can only leave F0 if the data pushes it; rows get the suffix _f0init
ROUND = "r1"  # "r1" = the 8 Nov–11 Nov round (backbones on the full train split, heads on the dev split); "r2" = the clean round of
# 12 Nov 2026 (ROUND2 below): backbones retrained on results/splits/backbone_train (3,200), heads on head_fit / head_stop (800 / 200),
# F3s on out-of-fold audio states, F3 checkpoints selected on dev HEA, 3 seeds everywhere, cells 240 / 320 / 480 x d 0 / 720
ROUND2 = dict(CELLS=[(240, 0), (240, 720), (320, 0), (320, 720), (480, 0), (480, 720), (640, 0), (640, 720)],   # Hikmet, 12 Nov 17:45:
              # fusion horizons up to 640 ms (the largest audio horizon below 720), 960 / 1600 ignored for now
              EARLY_SEEDS={}, EARLY_SEEDS_DEFAULT=[0, 1, 2],
              DEPTH_CELLS=[(240, 0), (240, 720), (320, 0), (320, 720), (480, 0), (480, 720), (640, 0), (640, 720)], DEPTH_AUDIO_BLOCKS=[6, 3],
              DEPTH_SEEDS={6: [0, 1, 2], 3: [0, 1, 2]}, CONTROL_CELLS=[(240, 0), (240, 720)], HEAD_SPLIT="head", HEAD_FIT_N=800,
              EARLY_CURVE_CELLS=[(240, 0), (240, 720), (320, 0), (320, 720), (480, 0), (480, 720), (640, 0), (640, 720)],   # F3s learning curve at every cell
              EPOCHS_CELLS=[(480, 0), (480, 720), (640, 0), (640, 720)], STATE_SOURCE_CELLS=[(480, 0)],   # epoch check of the F3 rungs at the horizons they were under-trained
              TLM_INIT_CELLS=[(240, 0), (320, 0), (480, 0), (640, 0)], ADAPTER_CELLS=[(240, 0), (320, 0), (480, 0), (640, 0)],
              F3_SELECT="hea", AUDIO_RUN="fcall_bb3200", AUDIO_FULL_TEST="output/audio_train/dump_fcall_bb3200_test1000",
              AUDIO_TRAINDEV="output/audio_train/dump_fcall_bb3200_traindev", AUDIO_LATENT_TRAINDEV="output/audio_train/latent_fcall_bb3200_traindev",
              AUDIO_SPLIT_NAME="bb3200", AUDIO_TRAIN_IDS="results/splits/backbone_train.txt",
              AUDIO_LATENT_FOLDS=["output/audio_train/latent_fcall_fold_a_traindev", "output/audio_train/latent_fcall_fold_b_traindev"],
              AUDIO_LATENT_A="output/audio_train/latent_fcall_bb3200_{split}_A{A}",
              AUDIO_LATENT_FOLDS_A=["output/audio_train/latent_fcall_fold_a_traindev_A{A}", "output/audio_train/latent_fcall_fold_b_traindev_A{A}"],
              AUDIO_SLIM="output/audio_train/dump_fcall_bb3200_{set}_h{h}_slim", TLM_DIR="output/tlm_r2/h{h}/d{d}",
              TLM_TRAIN_IDS="results/splits/backbone_train_plus_dev.txt", CELL_DIR="output/fusion_depth_r2", OUT_DIR="results/fusion_depth_r2")
EARLY_SEEDS_DEFAULT = [0]  # early: seeds of the cells not listed in EARLY_SEEDS
EARLY_CURVE_CELLS = []  # early_curve: cells of the F3s data-sufficiency check (r2: the two cells where early fusion matters most)
STATE_SOURCE_CELLS = []  # state_source: cells of the F3s state-source ablation (r2: [(480, 0)]); every arm = F3s at STATE_SOURCE_LA with the long recipe
STATE_SOURCE_LA = (6, 3)  # (injection block L, audio block A) of the ablation = the depth-sweep winner at the long horizons
STATE_SOURCE_ARMS = ["insample", "n1600b_mix", "n1600b_folda"]  # arms to run (see STATE_SOURCE_ARM_DOC); the reference arm is the regular
# F3s_L<L>_A<A> run (fold-model states for the 3,200 training dialogues, bb3200 states for dev + test)
STATE_SOURCE_ARM_DOC = {"insample": "trained on bb3200 states of its own 3,200 training dialogues (in-sample input), dev + test on bb3200",
                        "n1600b_mix": "the regular setup restricted to the 1,600 fold-b dialogues (+ dev): fold-a model states in training, bb3200 at dev + test",
                        "n1600b_folda": "the same 1,600 fold-b dialogues (+ dev) with the fold-a model everywhere: training, dev AND test states from fold a"}
# n1600b_mix vs n1600b_folda isolates the train / test state mismatch at equal data; insample vs the reference isolates the in-sample inflation
STATE_SOURCE_FOLD = ("fold_a", "results/splits/fold_a.txt", "results/splits/fold_b.txt")  # (fold model, its training ids, its out-of-fold ids)
AUDIO_LATENT_FOLD_MODEL = "output/audio_train/latent_fcall_{fold}_{split}_A{A}"  # export_fold: the fold model's block-A states; split = traindev (its
# out-of-fold half, from the r2 exports) | dev | test1000
TLM_INIT_CELLS = []  # tlm_init: cells where the F3 fine-tunes are warm-started from the cell's trained T-LM (TLM_DIR/best) instead of plain GPT-2
# (Hikmet, 18 Nov 2026: "run that for a few points and compare"; r2: the four delay-0 cells); long recipe, EARLY_SEEDS_DEFAULT seeds
TLM_INIT_KINDS = ["state", "mimi"]  # tlm_init: F3s ("state") and / or F3c ("mimi"); one kind per cluster task keeps a task under the time limit
TLM_INIT_CONFIGS = {"state": (6, 3), "mimi": (0, 6)}  # tlm_init: (injection block L, audio block A) per kind = the configurations whose
# from-scratch long runs exist at every cell (F3s L6/A3, F3c L0); keys F3s_L6_A3_tlminit_e15 / F3c_tlminit_e15 next to F3s_L6_A3_e15 / F3c_e15
LPFT = dict(probe_steps=1020, probe_lr=1e-4, lr=3e-5, warmup_steps=300)  # lpft: the probe-then-fine-tune warm start (Kumar et al. 2022) of
# F3c L0 from the cell's T-LM -- probe_steps steps of the projection alone at probe_lr (every loaded weight frozen), then everything at ONE
# rate `lr` (no 1e-3 for the already-trained head / timing embeddings) after a warm-up of warmup_steps; patience restarts at the probe's end.
# 20 Nov 2026: the plain warm start (tlm_init) lost its head start in the first 500 steps (the projection at 1e-3 perturbed the T-LM) and at
# 640 ms the step-0 patience closed before it recovered; this is the fair version.  Keys F3c_lpft_e15 next to F3c_tlminit_e15 / F3c_e15.
ADAPTER_CELLS = []  # adapter: cells of the frozen-T-LM audio adapter (r2: the four delay-0 cells); ADAPTER_KINDS input, EARLY_SEEDS_DEFAULT seeds
ADAPTER_KINDS = ["mimi"]  # adapter: the audio input -- "mimi" = the F3c input (cached codes); "state" = the bb3200 model's final states (A6,
# AUDIO_LATENT_TRAINDEV covers the head split), not run in r2
ADAPTER_BLOCK = {240: 0, 320: 0, 480: 6, 640: 6}  # adapter: injection block L per horizon = the depth winner of the full fine-tunes (L0 at 240 /
# 320, L6 at 480 / 640 ms; other horizons: 6)
ADAPTER_VARIANTS = ["P", "PL"]  # adapter: P = the audio projection alone on the frozen T-LM; PL = projection + LoRA (ADAPTER_LORA) on the blocks
# that process the audio (L .. 11, 0-based); the T-LM's weights, head and timing embeddings never change.  Keys F3c_adP / F3c_adPL (the
# horizon's block is in the run tag f3c_L<L>_ad<variant>), fitted on the HEAD split (head_fit to train, head_stop to stop) like F1: both
# backbones are frozen, so the adapter is a head in the protocol's sense and must not see the backbones' training dialogues
ADAPTER_LORA = dict(rank=8, alpha=16, dropout=0.05)  # adapter PL: rank-8 correction of the four matrices of every block after the injection
ADAPTER_RECIPE = dict(lr=1e-4, epochs=15, eval_every=250, patience=4, warmup_steps=100, lr_schedule="constant")  # adapter: one rate for the
# projection and the adapters (LoRA papers: 1e-4 .. 3e-4; the F1 head rate 1e-3 is for a fresh MLP on fixed features, these modules sit inside
# a pretrained network); ~256 steps per epoch on 800 dialogues, dev check every 250 steps, early stopping on dev HEA

F3_RECIPE = "long"  # every F3 fine-tune (early, depth, early_curve, epochs): "long" = F3_LONG (run tags / keys get the suffix _e<epochs>;
# Hikmet, 18 Nov 2026: no fixed 3-epoch budget anywhere, cap raised to 15) or "short" = the T-LM backbone recipe (3 epochs, linear decay;
# the rows without a suffix, trained before 18 Nov).  The tables resolve F3s / F3c / F3s_L<L>_A<A> to the long run when it exists.
EPOCHS_CELLS = []  # epochs: cells of the epoch check -- F3s / F3c retrained with F3_LONG (r2: 480 / 640 ms, where every 3-epoch run ended on
# its best checkpoint with the dev loss still falling, 14 Nov 2026)
F3_LONG = dict(epochs=15, eval_every=500, patience=4, lr_schedule="constant")  # epochs: up to 10 epochs, dev check every 500 steps (half an
# epoch at 3,200 dialogues), stop after 4 checks (2 epochs) without a dev-HEA gain, learning rate constant after the warm-up (the 3-epoch
# recipe decays it to zero at the planned end); rows F3s_e<epochs> / F3c_e<epochs>
EARLY_CURVE_N = [800, 1600]  # early_curve: backbone_train dialogues the F3s fine-tune trains on (the `early` run = all 3,200); rows F3s_n<N>
F3_SELECT = "auc"  # early / depth / controls: checkpoint selection of the fine-tuned T-LMs on dev frame AUC (r1) or dev HEA at matched ERC (r2)
AUDIO_LATENT_FOLDS = []  # F3s training input when non-empty: out-of-fold audio states (each training dialogue's state from the fold
# model that did not see it; the dirs are searched in order); empty = the full model's train/dev latents (in-sample, r1)
AUDIO_LATENT_FOLDS_A = []  # the same for a middle audio block ({A} is filled in)
AUDIO_SPLIT_NAME, AUDIO_TRAIN_IDS = "full", "results/fusion/train_ids.txt"  # export_audio: SPLIT_NAME / TRAIN_IDS of the backbone audio
# model in src/train/audio.py (r2: "bb3200", results/splits/backbone_train.txt), needed to export the dev split's states for F3 selection
TLM_TRAIN_IDS = None  # early / depth / controls: --dialogue_ids of the fine-tunes (r2: backbone_train + dev); None = the whole train/dev split
HEAD_FIT_IDS, HEAD_STOP_IDS = "results/splits/head_fit.txt", "results/splits/head_stop.txt"  # HEAD_SPLIT = "head": the carved-out head set
HEAD_ALL_IDS = "results/splits/head_all.txt"  # head_fit + head_stop: the --dialogue_ids of a T-LM fine-tune on the head split (adapter), head_stop = its --val_list
SPLIT_SEED = 0  # splits: seed of the shuffle that carves the clean round's sets out of the train split
SPLIT_SIZES = {"head": 1000, "head_fit": 800}  # splits: dialogues held out for the heads (fit + stop); the rest trains the backbones
SPLITS_DIR = "results/splits"
HEAD_FIT_N = 400  # heads with HEAD_SPLIT = "dev": dev dialogues the heads are fitted on (the last 100 of the split always stop the training);
# < 400 = the data-sufficiency check (learning curve): rows get the suffix _devfit_n<N>
INSAMPLE_HORIZONS = [240, 480, 960, 1600]  # insample: horizons compared (d = 0)
INSAMPLE_N = 500  # insample: dialogues drawn from the train split (the first INSAMPLE_N of TRAIN_IDS; dev = all 500, test = TEST_IDS)
ERC_TARGETS = (25, 15, 10)  # matched-ERC columns of the ladder table (the plan's budgets)
HEADLINE_SYSTEMS = [("audio", "audio only", "#6e6e6e", "-", "s"), ("tlm", "text only (T-LM)", "#6e6e6e", "--", "s"),
                    ("F1", "late fusion: MLP on the two frozen models", "#1f77b4", "-", "o"),
                    ("F3s_best", "early fusion: audio-model state, best depth", "#d62728", "-", "^"),
                    ("F3c_best", "early fusion: codec features, best depth", "#9467bd", "-", "^")]
# headline: the systems of summary_headline_by_horizon.{png,txt} (key, label, colour, line style, marker); F3s_best / F3c_best = the long-recipe
# early-fusion run at the horizon's depth winner (headline_key: ADAPTER_BLOCK, L0 at 240 / 320 ms, L6 at 480 / 640 ms; F3s with the middle audio block A3)
FIGURE_ERC = 15  # budget the figures are drawn at: the one every system reaches at every cell (at h = 240 the heads saturate below ERC 25)
HEAD_C = 1e4  # F0: inverse L2 strength of the logistic head (exp5's value)
AUDIO_RUN = "fcall"  # the matched multi-horizon audio model (src/train/audio.py)
AUDIO_HORIZONS = [240, 320, 480, 640, 960, 1280, 1600, 1920, 2240, 2560]  # head order of its dumps (train/audio HORIZONS_MS)
AUDIO_FULL_TEST = "output/audio_train/dump_fcall_test1000"  # the pipeline's full test dump: probs [T, 10] + latent [T, 1024]
AUDIO_TRAINDEV = "output/audio_train/dump_fcall_traindev"  # train/dev probs [T, 10] (train/audio traindev)
AUDIO_LATENT_TRAINDEV = "output/audio_train/latent_fcall_traindev"  # train/dev latents (export: train/audio traindev --set LATENT=True)
AUDIO_SLIM = "output/audio_train/dump_fcall_{set}_h{h}_slim"  # F0's one-column input per horizon; set = test1000 | traindev
AUDIO_LATENT_A = "output/audio_train/latent_fcall_{split}_A{A}"  # block-A states (A != 6) for the depth sweep; split = traindev | test1000 (train/audio export)
CODES = "output/audio_codes/{split}"  # cached Mimi codes (train/audio `codes`); split = train_dev | test -- F3c's input
VAD_JSON = "data/vad/train_dev_user_turns.json"  # train/tlm `vad`
TLM_DIR = "output/tlm/h{h}/d{d}"  # the cell's T-LM: best/ (checkpoint), merged_frame_probs.pt (test + train/dev probabilities)
TRAIN_IDS = "results/fusion/train_ids.txt"  # SpokenWOZ train split (4,200) -- D3: the heads use the full split
DEV_IDS = "results/fusion/dev_ids.txt"  # dev split (500): early stopping
TEST_IDS = "results/selected_984_dialogues.txt"  # P3: the test dialogues with an audio dump, pinned by `export`
CELL_DIR = "output/fusion_depth"  # per-cell states, checkpoints of the heads, tables, per-turn outcomes
OUT_DIR = "results/fusion_depth"
KEEP_STATES = False  # keep a cell's text states after `heads` (17 GB per cell)
BACKBONE_TLM_DIRS = {800: "results/tlm_r2_n800", 1600: "results/tlm_r2_n1600", 3200: "results/tlm_r2", 4200: "results/tlm"}  # tables, backbone
BACKBONE_TLM_OUT = {800: "output/tlm_r2_n800", 1600: "output/tlm_r2_n1600", 3200: "output/tlm_r2", 4200: "output/tlm"}  # records: the training
# folders of those backbones (train_log.jsonl, best_val.json), copied next to their tables for loss_curves()
# learning curve: T-LM tables by number of training dialogues (train/tlm with TRAIN_DIALOGUE_IDS = results/splits/backbone_train_n<N>_plus_dev.txt)
BACKBONE_AUDIO_TAGS = {1600: ["fcall_fold_a", "fcall_fold_b"], 3200: ["fcall_bb3200"], 4200: ["fcall"]}  # the same for the audio model:
# results/audio_matched/epa_metrics_audio_<tag>_test1000_h<h>.json (several tags = several models of that size, averaged)
BEST_TABLE_DELAYS = [0]  # tables: ASR delays of best_by_horizon.{md,png} (the winner per horizon with CI-based ties)
BEST_TABLE_SYSTEMS = ["audio", "tlm", "F0", "F1", "F2"]  # tables: columns of best_by_horizon (Hikmet, 13 Nov 2026: the reportable systems only)
BEST_TABLE_SYSTEMS_ALL = ["audio", "tlm", "F0", "F1", "F2", "F3s", "F3c"]  # tables: columns of best_by_horizon_all (every rung, early fusion included)
COMPARISON_SYSTEMS = [("F0", "F0 logit head", None), ("F1", "F1 state MLP", "f1_devfit"),
                      ("F3s_L0_A3", "F3s L0/A3, 3 ep", "f3s_L0_A3"), ("F3s_L6_A3", "F3s L6/A3, 3 ep", "f3s_L6_A3"),
                      ("F3s_L0_A3_e15", "F3s L0/A3, long", "f3s_L0_A3_e15"), ("F3s_L6_A3_e15", "F3s L6/A3, long", "f3s_L6_A3_e15"),
                      ("F3c_short", "F3c L0, 3 ep", "f3c_L0"), ("F3c_e15", "F3c L0, long", "f3c_L0_e15"), ("F3c_L6_e15", "F3c L6, long", "f3c_L6_e15"),
                      ("F3s_L6_A3_tlminit_e15", "F3s L6/A3, long, T-LM init", "f3s_L6_A3_tlminit_e15"), ("F3c_tlminit_e15", "F3c L0, long, T-LM init", "f3c_L0_tlminit_e15"),
                      ("F3c_lpft_e15", "F3c L0, long, T-LM init + probe", "f3c_L0_lpft_e15"),
                      ("F3c_adP", "F3c adapter P, frozen T-LM", "f3c_L{L}_adP"), ("F3c_adPL", "F3c adapter PL, frozen T-LM", "f3c_L{L}_adPL")]
# tables: columns of comparison_f0_f1_f3.md -- (ladder.json key, short label, run-record family = run_<family>_s<seed>.json, None = no training
# record); L = GPT-2 block that receives the audio, A = audio-model block the state comes from, "long" = F3_LONG, "3 ep" = the 3-epoch recipe
# (the main row F3c resolves to the long run in ladder.json, its 3-epoch run is stored as F3c_short), "T-LM init" = warm-started from the cell's T-LM (tlm_init) instead of plain GPT-2,
# "+ probe" = the lpft stage, "adapter P / PL" = the frozen T-LM with the projection / projection + LoRA at the horizon's block ({L} in the family = ADAPTER_BLOCK)
COMPARISON_DELAYS = [0]  # tables: ASR delays of comparison_f0_f1_f3.md
FOCUS_CURVES = [("F1", 480, 10), ("F1", 640, 10), ("F1", 320, 15), ("F2", 240, 15), ("F2", 480, 15), ("F2", 640, 10), ("F3s", 480, 15), ("F3s", 240, 15)]  # figures: data-sufficiency plots of one system at one horizon and ERC target (rung, horizon ms, ERC target)
DEVICE = "auto"  # export / heads
# A hyper-parameter variant of F1 / F2 (e.g. --set LR=3e-4, --set LAYERS=1 --set WIDTH=128, --set K=12) is scored next to the
# main rungs: its runs are tagged with the knobs that differ from the defaults below ("f2_lr0.0003_s0", row "F2_lr0.0003") and
# merged into the cell's summary.json, so the main F1 / F2 rows stay.  Use with --set "RUNGS=['F2']".
SMOKE = False  # laptop check: one cell, one seed, 1 epoch, the 50 pinned test dialogues split 30 / 10 / 10 as train / dev / test,
# the released audio model's local dump (output/audio_dump/test50_local_mps) and the pulled h960/d0 T-LM; everything under output/smoke/fusion_depth
# ==================================================================================

PY = sys.executable
_DEFAULTS = {"LR": LR, "LAYERS": LAYERS, "WIDTH": WIDTH, "K": K, "DROPOUT": DROPOUT}   # the recipe; a run that changes one is a variant


def variant_suffix():
    """'' for the recipe, else the changed knobs, e.g. '_lr0.0003' or '_L1_w128'."""
    g = globals()
    short = {"LR": "lr", "LAYERS": "L", "WIDTH": "w", "K": "K", "DROPOUT": "do"}
    return "".join(f"_{short[k]}{g[k]:g}" for k, v in _DEFAULTS.items() if g[k] != v)


TRAIN_JSON = "data/SpokenWOZ_full/text_5700_train_dev/data.json"
TEST_JSON = "data/SpokenWOZ_full/text_5700_test/data.json"
PROCESSED_TEST = "data/dump_full/spokenwoz/processed_test.json"
PROCESSED_TRAINDEV = "data/dump_traindev_meta/processed_test.json"
SMOKE_SETTINGS = dict(CELLS=[(960, 0)], SEEDS=[0], EPOCHS=1, DIALOGUES_PER_STEP=4, CELL_DIR="output/smoke/fusion_depth",
                      EARLY_SEEDS={}, DEPTH_CELLS=[(960, 0)], DEPTH_BLOCKS=[6], CONTROL_CELLS=[(960, 0)], EARLY_CURVE_CELLS=[(960, 0)], EARLY_CURVE_N=[800],
                      TLM_INIT_CELLS=[(960, 0)], TLM_INIT_KINDS=["mimi"], ADAPTER_CELLS=[(960, 0)], ADAPTER_VARIANTS=["PL"],
                      LPFT=dict(probe_steps=3, probe_lr=1e-4, lr=3e-5, warmup_steps=2),
                      ADAPTER_RECIPE=dict(lr=1e-4, epochs=15, eval_every=3, patience=4, warmup_steps=1, lr_schedule="constant"),
                      OUT_DIR="output/smoke/fusion_depth/results", AUDIO_FULL_TEST="output/audio_dump/test50_local_mps",
                      AUDIO_SLIM="output/audio_dump/test50_local_mps", TRAIN_IDS="output/smoke/fusion_depth/train_ids.txt",
                      DEV_IDS="output/smoke/fusion_depth/dev_ids.txt", TEST_IDS="output/smoke/fusion_depth/test_ids.txt")


def cell_name(h, d):
    return f"h{h}_d{d}"


def paths(h, d):
    c = f"{CELL_DIR}/{cell_name(h, d)}"
    return {"cell": c, "states_test": f"{c}/states_test", "states_traindev": f"{c}/states_traindev",
            "tlm_test": f"{c}/tlm_test", "tlm_traindev": f"{c}/tlm_traindev", "tlm": TLM_DIR.format(h=h, d=d)}


def ids_of(path):
    from src.common.paths import read_ids
    return read_ids(path)


def device():
    if DEVICE != "auto":
        return DEVICE
    import torch
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def complete(states_dir, ids):
    """True when every dialogue that can have a state file has one (dialogues without a scored turn get none, so the
    directory counts as complete when it is non-empty and no listed id is missing that the probabilities know)."""
    return os.path.isdir(states_dir) and len(os.listdir(states_dir)) >= 0.9 * len(ids)


def smoke_split():
    """The 50 pinned test dialogues as 30 train / 10 dev / 10 test (smoke only: never a reported number)."""
    ids = ids_of("results/selected_50_dialogues.txt")
    os.makedirs(CELL_DIR, exist_ok=True)
    for name, part in (("train", ids[10:40]), ("dev", ids[40:]), ("test", ids[:10])):
        open(f"{CELL_DIR}/{name}_ids.txt", "w").write("\n".join(part) + "\n")
    from src.common.paths import read_ids
    tr = read_ids("results/fusion/train_ids.txt")[:20] + read_ids("results/fusion/dev_ids.txt")[:5]
    open(f"{CELL_DIR}/f3_train_ids.txt", "w").write("\n".join(tr) + "\n")   # early-fusion smoke: 25 train/dev dialogues with local audio files


# ----------------------------------------------------------------------------- splits (CPU, once)
def splits():
    import random
    ids = sorted(ids_of(TRAIN_IDS))
    rng = random.Random(SPLIT_SEED); rng.shuffle(ids)
    n_head, n_fit = SPLIT_SIZES["head"], SPLIT_SIZES["head_fit"]
    head, backbone = sorted(ids[:n_head]), sorted(ids[n_head:])
    rng2 = random.Random(SPLIT_SEED + 1); bb = list(backbone); rng2.shuffle(bb)
    sets = {"head_fit": sorted(head[:n_fit]), "head_stop": sorted(head[n_fit:]), "backbone_train": backbone,
            "fold_a": sorted(bb[: len(bb) // 2]), "fold_b": sorted(bb[len(bb) // 2:]),
            "backbone_train_plus_dev": sorted(backbone + ids_of(DEV_IDS)), "head_all": head}
    os.makedirs(SPLITS_DIR, exist_ok=True)
    for name, lst in sets.items():
        open(f"{SPLITS_DIR}/{name}.txt", "w").write("\n".join(lst) + "\n")
    open(f"{SPLITS_DIR}/README.md", "w").write(
        "# Dialogue sets of the clean fusion round (exp7 stage `splits`, seed %d)\n\n" % SPLIT_SEED
        + f"Carved out of the SpokenWOZ train split (`{TRAIN_IDS}`, {len(ids)} dialogues) with a seeded shuffle:\n\n"
        + "\n".join(f"- `{n}.txt`: {len(l)} dialogues" for n, l in sets.items())
        + f"\n\nRoles: `backbone_train` trains the audio model and the T-LMs (early stopping on the dev split `{DEV_IDS}` as before;\n"
        "`backbone_train_plus_dev` is the id list their training reads); `head_all` = head_fit + head_stop (the dialogues the backbones\n"
        "are run over for the heads);\n"
        "`fold_a` / `fold_b` train the two out-of-fold audio models whose states feed F3s on the other half; `head_fit` / `head_stop`\n"
        "fit and stop the heads F0 / F1 / F2 (and the learning curve); the test set `results/selected_984_dialogues.txt` is untouched.\n"
        "No dialogue is used by two roles.\n")
    print("splits ->", SPLITS_DIR, {n: len(l) for n, l in sets.items()})


# ----------------------------------------------------------------------------- export (GPU)
def export_audio():
    if SMOKE:
        smoke_split()
        return
    if not os.path.exists(TEST_IDS):   # P3: the evaluation population of every fusion table, pinned once
        ids = sorted(f[:-3] for f in os.listdir(AUDIO_FULL_TEST) if f.endswith(".pt"))
        open(TEST_IDS, "w").write("\n".join(ids) + "\n")
        print(f"export_audio: pinned {len(ids)} test dialogues -> {TEST_IDS}")
    n_lat = len(glob.glob(f"{AUDIO_LATENT_TRAINDEV}/*.pt"))
    n_dump = len(glob.glob(f"{AUDIO_TRAINDEV}/*.pt"))
    if n_lat < n_dump or n_dump == 0:
        run(f"{PY} src/train/audio.py --stages traindev --set LATENT=True --set \"RUN_NAMES=['{AUDIO_RUN}']\" --set DEVICE='\"{device()}\"'")
    else:
        print(f"export_audio: train/dev latents present ({n_lat} dialogues)")
    for A in AUDIO_BLOCKS_EXPORT:   # the depth sweep's middle-block states, both splits (only missing files are written)
        for split in ("traindev", "test1000"):
            run(f"{PY} src/train/audio.py --stages traindev --set LATENT=True --set LATENT_BLOCK={A} --set \"LATENT_SPLIT='{split}'\" "
                f"--set \"RUN_NAMES=['{AUDIO_RUN}']\" --set DEVICE='\"{device()}\"'")
    if AUDIO_LATENT_FOLDS:   # r2: the dev split's states from the backbone model (F3 checkpoint selection; see audio_dirs), A = 6 and the
        name, split_name, train_ids = AUDIO_RUN.split("_", 1)[0], AUDIO_SPLIT_NAME, AUDIO_TRAIN_IDS   # depth sweep's middle blocks
        for A in [6] + [a for a in DEPTH_AUDIO_BLOCKS if a != 6]:
            lat = AUDIO_LATENT_TRAINDEV if A == 6 else AUDIO_LATENT_A.format(split="traindev", A=A)
            if all(os.path.exists(f"{lat}/{k}.pt") for k in ids_of(DEV_IDS)):
                print(f"export_audio: dev states present in {lat}")
                continue
            run(f"{PY} src/train/audio.py --stages traindev --set LATENT=True" + (f" --set LATENT_BLOCK={A}" if A != 6 else "")
                + f" --set \"SPLIT_NAME='{split_name}'\" --set \"TRAIN_IDS='{train_ids}'\" --set \"TRAINDEV_IDS='{DEV_IDS}'\""
                f" --set \"RUN_NAMES=['{name}']\" --set DEVICE='\"{device()}\"'")


def export_text():
    import torch
    for h, d in CELLS:
        P = paths(h, d)
        test_ids = "results/selected_50_dialogues.txt" if SMOKE else TEST_IDS   # the smoke's 30/10/10 split is inside the pinned 50
        head_ids = {"dev": DEV_IDS, "head": f"{SPLITS_DIR}/head_all.txt"}.get(HEAD_SPLIT)
        if HEAD_SPLIT == "head" and not os.path.exists(head_ids):
            open(head_ids, "w").write("\n".join(ids_of(HEAD_FIT_IDS) + ids_of(HEAD_STOP_IDS)) + "\n")
        splits = [("test", TEST_JSON, PROCESSED_TEST, test_ids)] + ([] if SMOKE else [("traindev", TRAIN_JSON, PROCESSED_TRAINDEV, head_ids)])
        os.makedirs(P["cell"], exist_ok=True)
        for split, data, processed, ids in splits:
            if complete(P[f"states_{split}"], ids_of(ids) if ids else ids_of(TRAIN_IDS) + ids_of(DEV_IDS)):
                print(f"{cell_name(h, d)} {split}: states present")
                continue
            run(f"{PY} -m src.tlm.evaluate --ckpt {P['tlm']}/best --delay_ms {d} --horizon_ms {h} --data {data} --processed {processed}"
                + (f" --ids {ids}" if ids else "") + f" --out {P[f'tlm_{split}']} --states_dir {P[f'states_{split}']} --device {device()}",
                log=f"{P['cell']}/export_{split}.log")
        if SMOKE:   # the smoke's T-LM probabilities come from this export (no merged file for the 50)
            torch.save(torch.load(f"{P['tlm_test']}/frame_probs.pt"), f"{P['cell']}/merged_frame_probs.pt")


# ----------------------------------------------------------------------------- heads (GPU)
def heads():
    import torch
    from src.fusion import heads as rungs
    from src.fusion.features import CellSources
    from src.fusion.head import cell_tag, fit_and_score

    dev = device()
    min_turn_frames = int(round(TRAIN_MIN_TURN_S * 12.5))
    train_ids, dev_ids, fit = TRAIN_IDS, DEV_IDS, ""
    if HEAD_SPLIT == "dev":   # heads on dialogues the backbones never trained on: HEAD_FIT_N of the dev split to fit, the last 100 to stop
        os.makedirs(OUT_DIR, exist_ok=True)
        all_dev = ids_of(DEV_IDS)
        n_stop = len(all_dev) // 2 if SMOKE else 100   # the smoke's dev split has 10 dialogues: half fit, half stop
        fit_n = len(all_dev) - n_stop if SMOKE else HEAD_FIT_N
        assert 1 <= fit_n <= len(all_dev) - n_stop, f"HEAD_FIT_N={HEAD_FIT_N}: the dev split has {len(all_dev)} dialogues, {n_stop} are kept to stop"
        fit = "_devfit" + (f"_n{HEAD_FIT_N}" if HEAD_FIT_N != 400 and not SMOKE else "")
        train_ids, dev_ids = f"{OUT_DIR}/devfit{fit[7:]}_fit_ids.txt", f"{OUT_DIR}/devfit_stop_ids.txt"
        open(train_ids, "w").write("\n".join(all_dev[:fit_n]) + "\n"); open(dev_ids, "w").write("\n".join(all_dev[-n_stop:]) + "\n")
    elif HEAD_SPLIT == "head":   # the clean round: the carved-out head set (HEAD_FIT_N of head_fit to fit, head_stop to stop)
        os.makedirs(OUT_DIR, exist_ok=True)
        all_fit = ids_of(HEAD_FIT_IDS)
        assert 1 <= HEAD_FIT_N <= len(all_fit), f"HEAD_FIT_N={HEAD_FIT_N}: head_fit has {len(all_fit)} dialogues"
        fit = "_devfit" + (f"_n{HEAD_FIT_N}" if HEAD_FIT_N != len(all_fit) else "")   # same row naming as the dev-split fit: "fitted on held-out dialogues"
        train_ids, dev_ids = f"{OUT_DIR}/headfit{fit[7:]}_fit_ids.txt", HEAD_STOP_IDS
        open(train_ids, "w").write("\n".join(all_fit[:HEAD_FIT_N]) + "\n")
    for h, d in CELLS:
        P = paths(h, d)
        cell = cell_name(h, d)
        out_cell = f"{OUT_DIR}/cells/{cell}"
        os.makedirs(out_cell, exist_ok=True)
        merged = f"{P['cell']}/merged_frame_probs.pt" if SMOKE else f"{P['tlm']}/merged_frame_probs.pt"
        tlm = torch.load(merged, map_location="cpu")
        # F0 and the single streams: exp5's head on the cell's inputs (per-turn outcomes + CIs included since 8 Nov 2026)
        slim = [AUDIO_SLIM.format(set="test1000", h=h)] + ([] if SMOKE else [AUDIO_SLIM.format(set="traindev", h=h)])
        targets = tuple(sorted(set(ERC_TARGETS) | {25, 20, 10}, reverse=True))   # exp5's budgets too, so the F0 tables stay comparable
        s0 = fit_and_score(d, merged, slim, train_ids, dev_ids, TEST_IDS, f"{P['cell']}/f0{fit}", h, min_turn_frames, 1.0, HEAD_C, quiet=True, targets=targets)
        prev = next((p for p in (f"{out_cell}/summary.json", f"{P['cell']}/summary.json") if os.path.exists(p)), None)   # a variant run adds to
        summary = json.load(open(prev)) if prev else {}                                                                    # the existing summary
        summary.update({"cell": cell, "horizon_ms": h, "delay_ms": d, "dialogues": s0["dialogues"], "turns": s0["turns"], f"F0{fit}": s0["fusion"],
                        "audio": s0["audio_only"], "tlm": s0["tlm_only"], f"F0{fit}_weights": s0["weights"], f"F0{fit}_val_auc": s0["val_auc"]})
        suffix = variant_suffix() + ("_f0init" if F1_INIT_F0 else "") + fit
        f0_init = (s0["weights"]["audio_logit"], s0["weights"]["tlm_logit"], s0["weights"]["audio*tlm"], s0["weights"]["bias"]) if F1_INIT_F0 else None
        if suffix:
            print(f"{cell}: variant {suffix} of {RUNGS}", flush=True)
        for name in ("fusion", "audio_only", "tlm_only"):
            for ext in ("txt", "json"):
                src_f = f"{P['cell']}/f0{fit}/epa_metrics_{cell_tag(d, name, h)}_h{h}.{ext}"
                shutil.copy(src_f, f"{out_cell}/{os.path.basename(src_f).replace('_fusion', '_fusion' + fit) if fit and name == 'fusion' else os.path.basename(src_f)}")
        print(f"{cell}: F0{fit} HEA {s0['fusion']['25']['HEA']} | audio {s0['audio_only']['25']['HEA']} | T-LM {s0['tlm_only']['25']['HEA']} (ERC~25)", flush=True)
        if not RUNGS:
            json.dump(summary, open(f"{P['cell']}/summary.json", "w"), indent=2)
            shutil.copy(f"{P['cell']}/summary.json", f"{out_cell}/summary.json")
            continue
        # F1 / F2
        head_idx = AUDIO_HORIZONS.index(h)
        src = CellSources([AUDIO_FULL_TEST, AUDIO_TRAINDEV], head_idx, tlm, [P["states_test"], P["states_traindev"]], [AUDIO_LATENT_TRAINDEV])
        ids = {s: src.available(ids_of(p)) for s, p in (("train", train_ids), ("dev", dev_ids), ("test", TEST_IDS))}
        print(f"{cell}: dialogues with every input: " + ", ".join(f"{s} {len(v)}" for s, v in ids.items()), flush=True)
        assert ids["train"] and ids["dev"] and ids["test"], f"{cell}: inputs missing (run export first)"
        for rung in RUNGS:
            summary[rung + suffix] = {}
            for seed in SEEDS:
                tag = f"{rung.lower()}{suffix}_s{seed}"
                model, info, alt = rungs.train(rung, src, ids["train"], ids["dev"], h // 80, min_turn_frames, seed, EPOCHS, PATIENCE, LR, WEIGHT_DECAY,
                                               BATCH_FRAMES, DIALOGUES_PER_STEP, K, WIDTH, LAYERS, DROPOUT, dev, SELECT, ERC_TARGETS,
                                               init_from_f0=f0_init if rung == "F1" else None)
                runs = [(rung + suffix, tag, model, info["best_epoch"])]
                if alt is not model:   # the other criterion's pick: a control row
                    runs.append((f"{rung}{suffix}_{info['alt_select']}", f"{rung.lower()}{suffix}{info['alt_select']}_s{seed}", alt, info["alt_epoch"]))
                for key, t, m, ep in runs:
                    torch.save(m.state_dict(), f"{P['cell']}/{t}.pt")
                    probs, aligned = rungs.predict(m, src, ids["test"], dev)
                    torch.save({k: torch.from_numpy(v).to(torch.float16) for k, v in probs.items()}, f"{P['cell']}/probs_{t}.pt")   # re-sweeps without the states
                    sc = rungs.score(probs, aligned, h, f"{P['cell']}/epa_metrics_{t}_h{h}", t, extra={"params": info["params"], "best_epoch": ep, "select": key}, targets=targets)
                    summary.setdefault(key, {})[str(seed)] = {**sc, "params": info["params"], "best_epoch": ep, "best_dev_auc": info["best_dev_auc"], "history": info["history"]}
                    json.dump({**info, "scored": key, "epoch": ep, "test": sc}, open(f"{P['cell']}/{t}.json", "w"), indent=2)
                    shutil.copy(f"{P['cell']}/{t}.json", f"{out_cell}/run_{t}.json")   # per-run record: tables are built from these (no shared file)
                    for ext in ("txt", "json"):
                        shutil.copy(f"{P['cell']}/epa_metrics_{t}_h{h}.{ext}", out_cell)
                    print(f"{cell}: {t} HEA {sc['25']['HEA']} [{sc['ci']['25']['lo']}, {sc['ci']['25']['hi']}] (ERC {sc['25']['ERC']}) "
                          f"epoch {ep} dev AUC {info['best_dev_auc']} params {info['params']}", flush=True)
                if alt is model:
                    summary.setdefault(f"{rung}{suffix}_{info['alt_select']}", {})[str(seed)] = {**summary[rung + suffix][str(seed)], "same_as_primary": True}
        json.dump(summary, open(f"{P['cell']}/summary.json", "w"), indent=2)
        shutil.copy(f"{P['cell']}/summary.json", f"{out_cell}/summary.json")
        if not KEEP_STATES:
            for s in ("states_test", "states_traindev"):
                shutil.rmtree(P[s], ignore_errors=True)
            print(f"{cell}: text states deleted (KEEP_STATES=False)")


# ----------------------------------------------------------------------------- early fusion / depth / controls (GPU)
def audio_dirs(kind, A, split):
    """Where the per-token audio input of a fine-tune run lives (space-separated dirs for --audio_dirs); split = train | test.
    Training states come from the out-of-fold models when AUDIO_LATENT_FOLDS is set (r2), else from the full model (r1)."""
    if kind == "mimi":
        return CODES.format(split="train_dev" if split == "train" else "test")
    if split == "test":
        return AUDIO_FULL_TEST if A == 6 else AUDIO_LATENT_A.format(split="test1000", A=A)
    full = AUDIO_LATENT_TRAINDEV if A == 6 else AUDIO_LATENT_A.format(split="traindev", A=A)
    folds = AUDIO_LATENT_FOLDS if A == 6 else [d.format(A=A) for d in AUDIO_LATENT_FOLDS_A]
    # Folds first (a training dialogue's state comes from the fold model that did not see it), then the full backbone model: the DEV
    # dialogues, on which the fine-tune's checkpoint is selected, are in neither fold, so they come from the backbone model -- the
    # same model whose states the test set is scored with.  12 Nov 2026: without this the dev set had no audio at all (zero vectors,
    # dev HEA 5-26, selection on noise) while the test set had, so every r2 F3s run of that day was discarded.
    dirs = list(folds) + [full] if folds else [full]
    if not SMOKE:
        missing = [k for k in ids_of(DEV_IDS) if not any(os.path.exists(f"{d}/{k}.pt") for d in dirs)]
        assert not missing, f"{len(missing)} dev dialogues without an audio state in {dirs} (e.g. {missing[:3]}): run the export_audio stage"
    return " ".join(dirs)


def train_log_events(out):
    """The events of a T-LM training log; a line cut short by a kill or a full disk is skipped, not fatal."""
    events = []
    p = f"{out}/train_log.jsonl"
    if os.path.exists(p):
        for line in open(p):
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    return events


def training_finished(out):
    """True when the run's log ends with a `done` or `early_stop` event and the checkpoint exists (interrupted runs are redone)."""
    return os.path.exists(f"{out}/best/model.pt") and any(e.get("event") in ("done", "early_stop") for e in train_log_events(out))


def finetune_run(h, d, tag, key, extra_train, test_audio_dir=None, train_ids=None):
    """One fine-tuned T-LM (src.tlm.train with `extra_train`), evaluated on TEST_IDS, packed, scored with CIs; writes the run
    record run_<tag>.json into the cell's results folder.  Skipped when the record exists (resumable)."""
    import torch
    import src.train.tlm as tlm_train
    from src.fusion import heads as rungs
    from src.tlm.evaluate import aligned_all
    from src.tlm.model import pack_checkpoint

    P = paths(h, d)
    cell = cell_name(h, d)
    out_cell = f"{OUT_DIR}/cells/{cell}"
    os.makedirs(out_cell, exist_ok=True)
    if os.path.exists(f"{out_cell}/run_{tag}.json"):
        print(f"{cell}: {tag} done, skipped")
        return
    out = f"{P['cell']}/{tag}"
    os.makedirs(P["cell"], exist_ok=True)
    tlm_train.DEVICE, tlm_train.SMOKE, tlm_train.PY = device(), SMOKE, PY   # the recipe of every T-LM cell, from its own script
    tlm_train.SELECT, tlm_train.TRAIN_DIALOGUE_IDS = F3_SELECT, train_ids or TLM_TRAIN_IDS   # early_curve: a subset of backbone_train
    extra_train += " --num_workers 0"   # the audio vectors are preloaded in the main process; workers would copy them
    if SMOKE:
        if not os.path.exists(f"{CELL_DIR}/f3_train_ids.txt"):
            smoke_split()
        extra_train += f" --dialogue_ids {CELL_DIR}/f3_train_ids.txt --max_train_turns 48 --max_val_turns 24"
    if not training_finished(out):   # a checkpoint from an interrupted run (quota, kill) is not a result: start over
        if os.path.isdir(out):
            shutil.rmtree(out)
        for f in (f"{out}.train.log", f"{out}.eval.log"):
            if os.path.exists(f):
                os.remove(f)
        run(tlm_train.train_cmd(out, d, h, extra=extra_train), log=f"{out}.train.log")
    audio_arg = f" --audio_dirs {test_audio_dir}" if test_audio_dir else ""
    if not os.path.exists(f"{out}/test/frame_probs.pt"):
        run(f"{PY} -m src.tlm.evaluate --ckpt {out}/best --delay_ms {d} --horizon_ms {h} --data {TEST_JSON} --processed {PROCESSED_TEST} "
            f"--ids {TEST_IDS} --out {out}/test --device {device()}{audio_arg}", log=f"{out}.eval.log")
    pack_checkpoint(f"{out}/best", CKPT_DTYPE)
    stored = torch.load(f"{out}/test/frame_probs.pt")
    keys = [k for k in ids_of(TEST_IDS) if k in stored]
    aligned, lengths = aligned_all(json.load(open(PROCESSED_TEST)), keys)
    probs = {k: stored[k].float().numpy()[:lengths[k]] for k in keys}
    targets = tuple(sorted(set(ERC_TARGETS) | {25, 20, 10}, reverse=True))
    log_events = train_log_events(out)
    params = next((int(round(e.get("trainable_M", e["params_M"]) * 1e6)) for e in log_events if e.get("event") == "model"), None)   # trainable (adapter: the new modules only)
    best = json.load(open(f"{out}/best_val.json")) if os.path.exists(f"{out}/best_val.json") else {}
    sc = rungs.score(probs, aligned, h, f"{P['cell']}/epa_metrics_{tag}_h{h}", tag, extra={"params": params, "select": key}, targets=targets)
    seed = int(tag.rsplit("_s", 1)[1])
    model_ev = next((e for e in log_events if e.get("event") == "model"), {})
    rec = {"rung": key, "scored": key, "seed": seed, "params": params, "epoch": best.get("step"), "best_dev_auc": round(best.get("auc", float("nan")), 4),
           "history": [e for e in log_events if e.get("event") == "val"], "train_extra": extra_train, "test": sc,
           "steps_per_epoch": model_ev.get("steps_per_epoch"), "total_steps": model_ev.get("total_steps"),   # since 14 Nov 2026: the
           "stopped": next((e["event"] for e in log_events if e.get("event") in ("early_stop", "done")), None),   # training loss every
           "train_history": [{k: e[k] for k in ("epoch", "step", "loss", "lr") if k in e} for e in log_events if e.get("event") == "train"]}   # 50 steps
    json.dump(rec, open(f"{out_cell}/run_{tag}.json", "w"), indent=2)
    for ext in ("txt", "json"):
        shutil.copy(f"{P['cell']}/epa_metrics_{tag}_h{h}.{ext}", out_cell)
    print(f"{cell}: {tag} HEA {sc['25']['HEA']} [{sc['ci']['25']['lo']}, {sc['ci']['25']['hi']}] (ERC {sc['25']['ERC']}) "
          f"dev AUC {rec['best_dev_auc']} params {params}", flush=True)


def f3_run(h, d, tag, key, seed, extra, test_audio_dir, train_ids=None, long=None):
    """One F3 fine-tune through finetune_run with the recipe of F3_RECIPE (`long` overrides): the long recipe adds its flags and the suffix
    _e<epochs> to the run tag (before _s<seed>) and to the summary key, so that long and 3-epoch runs of one configuration coexist."""
    if long is None:
        long = F3_RECIPE == "long"
    if long:
        t = F3_LONG
        extra += f" --epochs {t['epochs']} --eval_every {t['eval_every']} --patience {t['patience']} --lr_schedule {t['lr_schedule']}"
        tag, key = f"{tag}_e{t['epochs']}", f"{key}_e{t['epochs']}"
    finetune_run(h, d, f"{tag}_s{seed}", key, f"{extra} --seed {seed}", test_audio_dir, train_ids=train_ids)


def early():
    for h, d in CELLS:
        for kind in EARLY_KINDS:
            for seed in EARLY_SEEDS.get((h, d), EARLY_SEEDS_DEFAULT):
                key = ("F3s" if INJECT_BLOCK == 0 else f"F3s_L{INJECT_BLOCK}_A6") if kind == "state" else ("F3c" if INJECT_BLOCK == 0 else f"F3c_L{INJECT_BLOCK}")
                tag = f"f3s_L{INJECT_BLOCK}_A6" if kind == "state" else f"f3c_L{INJECT_BLOCK}"
                f3_run(h, d, tag, key, seed, f"--audio {kind} --audio_dirs {audio_dirs(kind, 6, 'train')} --inject_block {INJECT_BLOCK}", audio_dirs(kind, 6, "test"))


def depth():
    for h, d in DEPTH_CELLS:
        for A in DEPTH_AUDIO_BLOCKS:
            for L in DEPTH_BLOCKS:
                for seed in DEPTH_SEEDS[A]:
                    key = "F3s" if (L, A) == (0, 6) else f"F3s_L{L}_A{A}"
                    f3_run(h, d, f"f3s_L{L}_A{A}", key, seed, f"--audio state --audio_dirs {audio_dirs('state', A, 'train')} --inject_block {L}", audio_dirs("state", A, "test"))


def curve_ids(n):
    """results/splits/backbone_train_n<n>_plus_dev.txt: the first n of a seeded shuffle of backbone_train, plus the dev split (the
    fine-tune's --dialogue_ids restricts its validation dialogues too).  Written once; the file is the record."""
    import random
    path = f"{CELL_DIR if SMOKE else SPLITS_DIR}/backbone_train_n{n}_plus_dev.txt"   # smoke: never under results/
    if not os.path.exists(path):
        bb = list(ids_of(f"{SPLITS_DIR}/backbone_train.txt"))
        assert 1 <= n <= len(bb), f"EARLY_CURVE_N={n}: backbone_train has {len(bb)} dialogues"
        random.Random(SPLIT_SEED + 2).shuffle(bb)
        content = "\n".join(sorted(bb[:n]) + list(ids_of(DEV_IDS))) + "\n"   # built before the file is opened
        open(path, "w").write(content)
    return path


def early_curve():
    if SMOKE and not os.path.exists(DEV_IDS):
        smoke_split()
    for h, d in EARLY_CURVE_CELLS:
        for n in EARLY_CURVE_N:
            ids = curve_ids(n)
            for seed in EARLY_SEEDS.get((h, d), EARLY_SEEDS_DEFAULT):
                f3_run(h, d, f"f3s_L{INJECT_BLOCK}_A6_n{n}", f"F3s_n{n}", seed, f"--audio state --audio_dirs {audio_dirs('state', 6, 'train')} --inject_block {INJECT_BLOCK}",
                       audio_dirs("state", 6, "test"), train_ids=ids)


def epochs():
    """The F3 rungs of EPOCHS_CELLS retrained with the F3_LONG recipe (more epochs, early stopping, constant learning rate), same data,
    same seeds: rows F3s_e<E> / F3c_e<E> next to the 3-epoch `early` runs (epoch_check.txt, training_curves_epochs_*.png)."""
    for h, d in EPOCHS_CELLS:
        for kind in EARLY_KINDS:
            for seed in EARLY_SEEDS.get((h, d), EARLY_SEEDS_DEFAULT):
                key = ("F3s" if INJECT_BLOCK == 0 else f"F3s_L{INJECT_BLOCK}_A6") if kind == "state" else ("F3c" if INJECT_BLOCK == 0 else f"F3c_L{INJECT_BLOCK}")
                tag = f"f3s_L{INJECT_BLOCK}_A6" if kind == "state" else f"f3c_L{INJECT_BLOCK}"
                f3_run(h, d, tag, key, seed, f"--audio {kind} --audio_dirs {audio_dirs(kind, 6, 'train')} --inject_block {INJECT_BLOCK}", audio_dirs(kind, 6, "test"), long=True)


def export_fold():
    """GPU, once: the extra audio-state exports of the state-source ablation, from the cached Mimi codes (no audio pipeline, no resample cache):
    (i) the fold model's block-A states of the DEV dialogues (latent_fcall_<fold>_dev_A<A>) and of the TEST set (latent_fcall_<fold>_test1000_A<A>), (ii) the bb3200 model's block-A states of its own 3,200 training dialogues (~12 GB; delete after the
    ablation).  Only missing files are written; A = STATE_SOURCE_LA[1]."""
    A = STATE_SOURCE_LA[1]
    fold, fold_ids, _ = STATE_SOURCE_FOLD
    base = f"{PY} src/train/audio.py --stages traindev --set LATENT=True --set LATENT_BLOCK={A} --set \"RUN_NAMES=['fcall']\" --set DEVICE='\"{device()}\"' --set \"TRAINDEV_SET='test50'\""
    # the dev states go to their OWN folder (latent_<fold>_dev_A<A>): added to the fold's traindev folder they would silently replace the
    # bb3200 dev states of every regular F3s run (audio_dirs lists the fold folders first)
    run(f"{base} --set \"SPLIT_NAME='{fold}'\" --set \"TRAIN_IDS='{fold_ids}'\" --set \"LATENT_SPLIT='dev'\" --set \"TRAINDEV_IDS='{DEV_IDS}'\"")
    run(f"{base} --set \"SPLIT_NAME='{fold}'\" --set \"TRAIN_IDS='{fold_ids}'\" --set \"LATENT_SPLIT='test1000'\" --set \"TRAINDEV_IDS='{TEST_IDS}'\"")
    run(f"{base} --set \"SPLIT_NAME='{AUDIO_SPLIT_NAME}'\" --set \"TRAIN_IDS='{AUDIO_TRAIN_IDS}'\" --set \"TRAINDEV_IDS='{AUDIO_TRAIN_IDS}'\"")


def state_source():
    """The F3s state-source ablation (STATE_SOURCE_ARMS at STATE_SOURCE_CELLS, F3s at STATE_SOURCE_LA, long recipe, EARLY_SEEDS_DEFAULT seeds):
    keys F3s_L<L>_A<A>_<arm>_e<E>, rows in state_source.txt next to the reference run."""
    L, A = STATE_SOURCE_LA
    fold, fold_ids, oof_ids = STATE_SOURCE_FOLD
    sub = f"{SPLITS_DIR}/{os.path.basename(oof_ids)[:-4]}_plus_dev.txt"   # the out-of-fold half + dev (the fine-tune's --dialogue_ids covers both)
    if not os.path.exists(sub):
        open(sub, "w").write("\n".join(list(ids_of(oof_ids)) + list(ids_of(DEV_IDS))) + "\n")
    full_A = AUDIO_LATENT_A.format(split="traindev", A=A)
    arms = {"insample": (full_A, audio_dirs("state", A, "test"), None),
            "n1600b_mix": (audio_dirs("state", A, "train"), audio_dirs("state", A, "test"), sub),
            "n1600b_folda": (" ".join(AUDIO_LATENT_FOLD_MODEL.format(fold=fold, split=sp, A=A) for sp in ("traindev", "dev")),
                             AUDIO_LATENT_FOLD_MODEL.format(fold=fold, split="test1000", A=A), sub)}
    for h, d in STATE_SOURCE_CELLS:
        for arm in STATE_SOURCE_ARMS:
            train_dirs, test_dir, ids = arms[arm]
            for seed in EARLY_SEEDS.get((h, d), EARLY_SEEDS_DEFAULT):
                f3_run(h, d, f"f3s_L{L}_A{A}_{arm}", f"F3s_L{L}_A{A}_{arm}", seed, f"--audio state --audio_dirs {train_dirs} --inject_block {L}", test_dir, train_ids=ids)


def state_source_table():
    """OUT_DIR/state_source.txt: the state-source arms against the reference F3s run and the 1,600-dialogue learning-curve point, per
    STATE_SOURCE_CELLS cell: HEA (sd) [CI] at the ERC targets, seeds, training dialogues, where the training / dev / test states come from."""
    L, A = STATE_SOURCE_LA
    cells = load_cells()
    E = F3_LONG["epochs"]
    rows = [(f"F3s_L{L}_A{A}_e{E}", "reference: fold-model states in training (3,200 dialogues), bb3200 at dev + test", "3,200")] + \
           [(f"F3s_L{L}_A{A}_{arm}_e{E}", STATE_SOURCE_ARM_DOC[arm], "3,200" if arm == "insample" else "1,600") for arm in STATE_SOURCE_ARMS]
    out = ["# F3s state-source ablation (state_source stage): where the audio states come from decides what the fine-tune learns to trust.",
           f"# F3s with the audio injected at GPT-2 block {L} from audio block {A}, long recipe ({F3_LONG}), test = the 984 test dialogues.",
           "# HEA at the matched ERC target: mean over seeds (sd) [95 % bootstrap CI over dialogues, seed 0].  Read: n1600b_folda vs n1600b_mix = the",
           "# cost of the train / test state mismatch at equal data; insample vs reference = the cost / benefit of in-sample training states.", ""]
    for h, d in STATE_SOURCE_CELLS:
        s = cells.get((h, d))
        if not s:
            continue
        out.append(f"## h = {h} ms, ASR delay = {d} ms")
        for key, doc, n in rows:
            cols = []
            for t in ERC_TARGETS:
                r = rung_stats(s, key, t, resolve=False)
                cols.append(" " * 30 if r is None else f"ERC~{t}: {r['hea']:5.1f} ({(r['sd'] or 0):.1f}) [{r['lo']:4.1f},{r['hi']:4.1f}] n={r['n']}")
            out.append(f"{key:28s} {n:>6s} dialogues | " + " | ".join(cols) + f"\n{'':28s}   {doc}")
        out.append("")
    open(f"{OUT_DIR}/state_source.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def tlm_init():
    """F3 warm-started from the cell's trained T-LM (src.tlm.train --init TLM_DIR/best: every weight but the zero audio projection, a dev
    check at step 0) instead of plain GPT-2, for TLM_INIT_KINDS at TLM_INIT_CONFIGS, long recipe, at TLM_INIT_CELLS: tags <tag>_tlminit,
    keys <key>_tlminit (f3_run adds _e<E>) -> tlm_init.txt next to the from-scratch runs.  Caveat: the T-LM was trained on the same
    3,200 dialogues, so its text predictions are in-sample during the fine-tune (the audio gets a weaker gradient than on fresh data)."""
    for h, d in TLM_INIT_CELLS:
        ckpt = f"{TLM_DIR.format(h=h, d=d)}/best"
        assert os.path.isfile(f"{ckpt}/model.pt"), f"tlm_init: no T-LM checkpoint at {ckpt}"
        for kind in TLM_INIT_KINDS:
            L, A = TLM_INIT_CONFIGS[kind]
            tag = f"f3s_L{L}_A{A}_tlminit" if kind == "state" else f"f3c_L{L}_tlminit"
            key = f"F3s_L{L}_A{A}_tlminit" if kind == "state" else ("F3c" if L == 0 else f"F3c_L{L}") + "_tlminit"
            for seed in EARLY_SEEDS.get((h, d), EARLY_SEEDS_DEFAULT):
                f3_run(h, d, tag, key, seed, f"--audio {kind} --audio_dirs {audio_dirs(kind, A, 'train')} --inject_block {L} --init {ckpt}", audio_dirs(kind, A, "test"))


def lpft():
    """The fair warm start (stage lpft, LPFT): F3c L0 from the cell's T-LM with the projection-only probe first (src.tlm.train --probe_steps),
    then everything at one rate; the long recipe otherwise; keys F3c_lpft_e15 (tags f3c_L0_lpft_e15_s<seed>) -> rows in tlm_init.txt."""
    L, A = TLM_INIT_CONFIGS["mimi"]
    t = LPFT
    for h, d in TLM_INIT_CELLS:
        ckpt = f"{TLM_DIR.format(h=h, d=d)}/best"
        assert os.path.isfile(f"{ckpt}/model.pt"), f"lpft: no T-LM checkpoint at {ckpt}"
        for seed in EARLY_SEEDS.get((h, d), EARLY_SEEDS_DEFAULT):
            f3_run(h, d, f"f3c_L{L}_lpft", ("F3c" if L == 0 else f"F3c_L{L}") + "_lpft", seed,
                   f"--audio mimi --audio_dirs {audio_dirs('mimi', A, 'train')} --inject_block {L} --init {ckpt} --probe_steps {t['probe_steps']} "
                   f"--probe_lr {t['probe_lr']} --lr {t['lr']} --head_lr {t['lr']} --warmup_steps {t['warmup_steps']}", audio_dirs("mimi", A, "test"))


def adapter():
    """The frozen T-LM with an audio adapter (stage adapter): per ADAPTER_CELLS cell, kind and ADAPTER_VARIANTS variant, the cell's T-LM
    (--init --freeze_backbone) with the audio injected at ADAPTER_BLOCK[h] through the projection (P) or projection + LoRA (PL), fitted on
    the head split (head_fit trains, head_stop stops) with ADAPTER_RECIPE; keys F3c_ad<variant>, tags f3c_L<L>_ad<variant>_s<seed> -> adapter.txt."""
    t, lo = ADAPTER_RECIPE, ADAPTER_LORA
    for h, d in ADAPTER_CELLS:
        ckpt = f"{TLM_DIR.format(h=h, d=d)}/best"
        assert os.path.isfile(f"{ckpt}/model.pt"), f"adapter: no T-LM checkpoint at {ckpt}"
        L = ADAPTER_BLOCK.get(h, 6)
        for kind in ADAPTER_KINDS:
            fam, key = ("f3c", "F3c") if kind == "mimi" else ("f3s", "F3s")
            for variant in ADAPTER_VARIANTS:
                extra = (f"--audio {kind} --audio_dirs {audio_dirs(kind, 6, 'train')} --inject_block {L} --init {ckpt} --freeze_backbone "
                         f"--lr {t['lr']} --head_lr {t['lr']} --epochs {t['epochs']} --eval_every {t['eval_every']} --patience {t['patience']} "
                         f"--warmup_steps {t['warmup_steps']} --lr_schedule {t['lr_schedule']}")
                if variant == "PL":
                    extra += f" --lora_rank {lo['rank']} --lora_alpha {lo['alpha']} --lora_dropout {lo['dropout']} --lora_blocks after"
                if not SMOKE:   # the head split: --dialogue_ids = head_fit + head_stop, --val_list = head_stop (the smoke keeps its own ids)
                    extra += f" --val_list {HEAD_STOP_IDS}"
                for seed in EARLY_SEEDS.get((h, d), EARLY_SEEDS_DEFAULT):
                    finetune_run(h, d, f"{fam}_L{L}_ad{variant}_s{seed}", f"{key}_ad{variant}", f"{extra} --seed {seed}", audio_dirs(kind, 6, "test"),
                                 train_ids=None if SMOKE else HEAD_ALL_IDS)


def family_steps(h, d, fam):
    """' | selected <step>, trained <steps> steps, stop: <how>' of a run family in a cell (means over its run records), '' without records."""
    import numpy as np
    recs = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT_DIR}/cells/{cell_name(h, d)}/run_{fam}_s*.json"))]
    if not recs:
        return ""
    sel = [r.get("epoch") or 0 for r in recs]; trained = [(r.get("history") or [{}])[-1].get("step", 0) for r in recs]
    stops = sorted({str(r.get("stopped")) for r in recs})
    return f" | selected {np.mean(sel):6.0f}, trained {np.mean(trained):6.0f} steps, stop: {'/'.join(stops)}"


def stat_cols(s, key):
    """The 'ERC~t: HEA (sd) [lo,hi] n=' columns of one key at the ERC targets (blank where the key has no table)."""
    cols = []
    for t in ERC_TARGETS:
        r = rung_stats(s, key, t, resolve=False)
        cols.append(" " * 30 if r is None else f"ERC~{t}: {r['hea']:5.1f} ({(r['sd'] or 0):.1f}) [{r['lo']:4.1f},{r['hi']:4.1f}] n={r['n']}")
    return cols


def tlm_init_table():
    """OUT_DIR/tlm_init.txt: per TLM_INIT_CELLS cell and kind, the T-LM the warm start begins from, the from-scratch F3 run, the plain
    warm start and (F3c) the probe-first one: HEA (sd) [CI] at the ERC targets, the selected step and the steps trained (mean over seeds),
    how training stopped."""
    cells = load_cells()
    E = F3_LONG["epochs"]
    out = ["# F3 warm-started from the cell's T-LM (tlm_init stage, src.tlm.train --init) against the same configuration trained from plain GPT-2;",
           f"# *_lpft = the lpft stage: a projection-only probe of {LPFT['probe_steps']} steps at {LPFT['probe_lr']} first, then everything at {LPFT['lr']} (Kumar et al. 2022).",
           f"# Long recipe ({F3_LONG}), test = the 984 test dialogues; HEA at the matched ERC target: mean over seeds (sd) [95 % bootstrap CI over",
           "# dialogues, seed 0].  'selected' = the dev-HEA-selected step (0 = the T-LM itself, never improved on); 'trained' = steps until the stop.",
           "# Caveat: the T-LM saw the fine-tune's 3,200 training dialogues, so its text side is in-sample there during the fine-tune.", ""]
    for h, d in TLM_INIT_CELLS:
        s = cells.get((h, d))
        if not s:
            continue
        out.append(f"## h = {h} ms, ASR delay = {d} ms")
        rows = [("tlm", "the cell's T-LM (the warm start's step 0)", None)]
        for kind in TLM_INIT_KINDS:
            L, A = TLM_INIT_CONFIGS[kind]
            base = f"F3s_L{L}_A{A}" if kind == "state" else ("F3c" if L == 0 else f"F3c_L{L}")
            fam = f"f3s_L{L}_A{A}" if kind == "state" else f"f3c_L{L}"
            rows += [(f"{base}_e{E}", f"{base} from plain GPT-2", f"{fam}_e{E}"), (f"{base}_tlminit_e{E}", f"{base} from the T-LM", f"{fam}_tlminit_e{E}")]
            if kind == "mimi":
                rows.append((f"{base}_lpft_e{E}", f"{base} from the T-LM, projection probe first (lpft)", f"{fam}_lpft_e{E}"))
        for key, doc, fam in rows:
            if key not in s:
                continue
            out.append(f"{key:26s} | " + " | ".join(stat_cols(s, key)) + (family_steps(h, d, fam) if fam else "") + f"\n{'':26s}   {doc}")
        out.append("")
    open(f"{OUT_DIR}/tlm_init.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def adapter_table():
    """OUT_DIR/adapter.txt: per ADAPTER_CELLS cell, the T-LM, F1 (head-split fit), the full F3c fine-tune at the same injection block (from
    plain GPT-2 on the train split) and the adapter variants: HEA (sd) [CI] at the ERC targets, trainable parameters, selected / trained steps."""
    cells = load_cells()
    E = F3_LONG["epochs"]
    if not any(k.startswith(("F3c_ad", "F3s_ad")) for (h, d), s in cells.items() if (h, d) in ADAPTER_CELLS for k in s):
        print("adapter_table: no adapter runs yet, nothing written")
        return
    out = ["# The frozen T-LM with an audio adapter (adapter stage, src.tlm.train --freeze_backbone): the audio enters at the horizon's injection block as",
           "# in F3c, but no T-LM weight changes -- P = the projection alone, PL = projection + LoRA on the blocks after the injection (ADAPTER_LORA);",
           "# fitted on the head split (head_fit / head_stop) like F1, so nothing is in-sample.  Against: the T-LM, F1 (head split) and the full F3c",
           f"# fine-tune at the same block (from plain GPT-2 on the train split, long recipe).  Recipe {ADAPTER_RECIPE}; LoRA {ADAPTER_LORA};",
           "# test = the 984 test dialogues; HEA at the matched ERC target: mean over seeds (sd) [95 % bootstrap CI over dialogues, seed 0];",
           "# 'params' = trainable parameters; 'selected' = the dev-HEA-selected step (0 = the T-LM itself).",
           "# Read: adapter ~ F3c = the gain of F3c over F1 is audio entering mid-network; adapter ~ F1 = it is the retraining of the text weights.", ""]
    for h, d in ADAPTER_CELLS:
        s = cells.get((h, d))
        if not s:
            continue
        L = ADAPTER_BLOCK.get(h, 6)
        out.append(f"## h = {h} ms, ASR delay = {d} ms   (injection block L = {L})")
        rows = [("tlm", "the cell's T-LM (the adapter's step 0)", None), (main_key(s, "F1"), "F1 state MLP on the frozen backbones (head split)", None),
                (("F3c" if L == 0 else f"F3c_L{L}") + f"_e{E}", f"F3c L{L} fully fine-tuned from plain GPT-2 (train split, long recipe)", f"f3c_L{L}_e{E}")]
        for kind in ADAPTER_KINDS:
            fam, key = ("f3c", "F3c") if kind == "mimi" else ("f3s", "F3s")
            for variant in ADAPTER_VARIANTS:
                rows.append((f"{key}_ad{variant}", f"frozen T-LM + {'projection' if variant == 'P' else 'projection + LoRA'} at block {L} ({kind} input)", f"{fam}_L{L}_ad{variant}"))
        for key, doc, fam in rows:
            if key not in s:
                continue
            p = rung_stats(s, key, ERC_TARGETS[0], resolve=False)
            params = "-" if p is None or p.get("params") is None else f"{p['params'] / 1e6:.2f}M"
            out.append(f"{key:16s} {params:>8s} | " + " | ".join(stat_cols(s, key)) + (family_steps(h, d, fam) if fam else "") + f"\n{'':25s}   {doc}")
        out.append("")
    open(f"{OUT_DIR}/adapter.txt", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def controls():
    for h, d in CONTROL_CELLS:
        finetune_run(h, d, "tlm_nostale_s0", "T-LM_nostale", "--no_staleness --seed 0")


# ----------------------------------------------------------------------------- in-sample inflation of the backbones (CPU)
def insample():
    """HEA at matched ERC of the audio model (head of h) and of the T-LM (trained at h, d = 0) on (i) dialogues of their own
    training split, (ii) the dev split (their early-stopping set), (iii) the test set.  The heads of this experiment are
    fitted on (i): the gap (i) - (iii) is the in-sample inflation of the inputs they see."""
    import torch
    from src.common.dumps import load_dump
    from src.common.metrics import matched_rows, sweep
    targets = (25, 15, 10)
    splits = {"train": ids_of(TRAIN_IDS)[:INSAMPLE_N], "dev": ids_of(DEV_IDS), "test": ids_of(TEST_IDS)}
    L = ["# Backbones on their own training dialogues vs dev vs test (HEA at matched ERC, turns >= 1 s, ASR delay 0).  The fusion heads are",
         "# fitted on train-split frames: both backbones saw those dialogues in training (dev = their early-stopping set), so the inputs",
         f"# the heads learn from are in-sample.  train = the first {INSAMPLE_N} dialogues of {TRAIN_IDS}; dev = {DEV_IDS}; test = {TEST_IDS}.", ""]
    out = {}
    L.append(f"{'h (ms)':>6} {'stream':8s} {'split':6s} {'dlg':>5} {'turns':>6} | " + " | ".join(f"ERC~{t}: HEA  (ERC)" for t in targets))
    for h in INSAMPLE_HORIZONS:
        tlm = torch.load(f"{TLM_DIR.format(h=h, d=0)}/merged_frame_probs.pt", map_location="cpu")
        for split, ids in splits.items():
            dump = AUDIO_SLIM.format(set="test1000" if split == "test" else "traindev", h=h)
            if not os.path.isdir(dump):
                print(f"insample: {dump} missing, skipped"); continue
            pa, al = load_dump(dump, ids=set(ids))
            for stream in ("audio", "tlm"):
                if stream == "tlm":
                    probs = {k: tlm[k].float().numpy()[:len(al[k])] for k in pa if k in tlm}
                    aligned = {k: al[k][:len(probs[k])] for k in probs}
                else:
                    probs, aligned = pa, al
                n, nt, rows = sweep(probs, aligned, horizon_ms=h)
                m = matched_rows(rows, targets)
                out[f"h{h}_{stream}_{split}"] = {"dialogues": n, "turns": nt, **{str(t): m[t] for t in targets}}
                L.append(f"{h:6d} {stream:8s} {split:6s} {n:5d} {nt:6d} | " + " | ".join(f"      {m[t]['HEA']:5.1f} ({m[t]['ERC']:4.1f})" for t in targets))
        L.append("")
    L.append("# inflation = HEA(train) - HEA(test) per stream and horizon, ERC~15")
    for h in INSAMPLE_HORIZONS:
        parts = []
        for stream in ("audio", "tlm"):
            a, b = out.get(f"h{h}_{stream}_train"), out.get(f"h{h}_{stream}_test")
            if a and b:
                parts.append(f"{stream}: {a['15']['HEA'] - b['15']['HEA']:+5.1f}")
        L.append(f"{h:6d}  " + "   ".join(parts))
    os.makedirs(OUT_DIR, exist_ok=True)
    open(f"{OUT_DIR}/backbone_train_vs_test.txt", "w").write("\n".join(L) + "\n")
    json.dump(out, open(f"{OUT_DIR}/backbone_train_vs_test.json", "w"), indent=2)
    print("\n".join(L))


# ----------------------------------------------------------------------------- tables (CPU)
def load_cells():
    """Per cell: summary.json (F0, audio, T-LM, counts) + every run_<tag>.json (F1 / F2 and their variants, one file per
    seed and selection, keyed by its "scored" name).  Concurrent variant jobs of one cell overwrite each other's keys in
    summary.json (8 Nov 2026), so the per-run files are the record for the heads."""
    cells = {}
    for h, d in CELLS:
        cdir = f"{OUT_DIR}/cells/{cell_name(h, d)}"
        p = f"{cdir}/summary.json"
        if not os.path.exists(p):
            continue
        s = json.load(open(p))
        for f in sorted(glob.glob(f"{cdir}/run_*.json")):
            r = json.load(open(f))
            s.setdefault(r["scored"], {})[str(r["seed"])] = {**r["test"], "params": r["params"], "best_epoch": r["epoch"],
                                                               "best_dev_auc": r["best_dev_auc"], "history": r["history"]}
        cells[(h, d)] = s
    return cells


def rung_stats(s, rung, t, resolve=True):
    """(mean HEA over seeds, sd over seeds, CI lo/hi of seed 0, MRA, PAR, ERC, params) at matched ERC target t.  With
    `resolve` (the main rows) F0 / F1 / F2 mean the HEAD_SPLIT fit (main_key); the superseded rows pass the key as is."""
    import numpy as np
    if resolve and rung in ("F0", "F1", "F2"):
        rung = main_key(s, rung)
    if resolve and rung.startswith("F3"):
        rung = f3_key(s, rung)
    if rung in ("audio", "tlm") or rung.startswith("F0"):   # single sweeps (F0 and its dev-split variant: no seeds)
        r = s.get(rung)
        if not r:
            return None
        return dict(hea=r[str(t)]["HEA"], sd=None, lo=r["ci"][str(t)]["lo"], hi=r["ci"][str(t)]["hi"], mra=r[str(t)]["MRA_ms"],
                    par=r[str(t)]["PAR"], erc=r[str(t)]["ERC"], params=4 if rung.startswith("F0") else 0, n=1)
    runs = s.get(rung, {})
    if not runs:
        return None
    heas = [r[str(t)]["HEA"] for r in runs.values()]
    first = runs[sorted(runs)[0]]
    return dict(hea=float(np.mean(heas)), sd=float(np.std(heas)) if len(heas) > 1 else None, lo=first["ci"][str(t)]["lo"], hi=first["ci"][str(t)]["hi"],
                mra=float(np.mean([r[str(t)]["MRA_ms"] for r in runs.values()])), par=float(np.mean([r[str(t)]["PAR"] for r in runs.values()])),
                erc=float(np.mean([r[str(t)]["ERC"] for r in runs.values()])), params=first["params"], n=len(heas))


ROWS = [("audio", "audio only (matched model, head of h)"), ("tlm", "T-LM only (trained at h, d)"), ("F0", "F0 logit head"),
        ("F1", "F1 representation MLP"), ("F2", "F2 fusion transformer, 2 s"),
        ("F3s", "F3s@0: audio state into GPT-2 input, fine-tuned"), ("F3c", "F3c: Mimi vectors into GPT-2 input, fine-tuned")]
CONTROL_ROWS = [("F1_auc", "F1, dev-AUC selected (control)"), ("F2_auc", "F2, dev-AUC selected (control)"),
                ("F1_hea", "F1, dev-HEA selected (control)"), ("F2_hea", "F2, dev-HEA selected (control)"),
                ("T-LM_nostale", "T-LM without the staleness clock (control)"),
                ("F1_devfit_auc", "F1, dev-AUC selected (control)"), ("F2_devfit_auc", "F2, dev-AUC selected (control)")]   # whichever exist
OTHER_FIT_ROWS = {"dev": [("F0", "F0 fitted on the train split (in-sample, superseded)"), ("F1", "F1 fitted on the train split (superseded)"),
                          ("F2", "F2 fitted on the train split (superseded)"), ("F1_auc", "F1 train-split fit, dev-AUC selected"),
                          ("F2_auc", "F2 train-split fit, dev-AUC selected")],
                  "train": [("F0_devfit", "F0 fitted on the dev split (control)"), ("F1_devfit", "F1 fitted on the dev split (control)"),
                            ("F2_devfit", "F2 fitted on the dev split (control)")]}


def f3_key(s, key):
    """The summary key behind an F3 row: the F3_LONG run (key_e<epochs>) when F3_RECIPE is long and it exists, else the key itself."""
    long = f"{key}_e{F3_LONG['epochs']}"
    return long if F3_RECIPE == "long" and long in s else key


def main_key(s, rung):
    """The summary key behind a main row: the HEAD_SPLIT fit of F0 / F1 / F2 when it exists, else the other fit."""
    if rung in ("F0", "F1", "F2"):
        pref = [rung + "_devfit", rung] if HEAD_SPLIT in ("dev", "head") else [rung, rung + "_devfit"]
        for k in pref:
            if k in s:
                return k
    return rung


def row_label(key):
    """Label of a key outside ROWS / CONTROL_ROWS: depth-sweep runs F3s_L<L>_A<A>, hyper-parameter variants, the long-recipe suffix _e<E>."""
    import re
    m = re.match(r"(.+)_e(\d+)$", key)
    if m and not re.match(r"(F3[sc])_e(\d+)$", key):   # long-recipe variant of another key (the bare F3s_e<E> / F3c_e<E> keep their epoch-check label)
        base = dict(ROWS).get(m[1]) or row_label(m[1])
        return f"{base.replace(' (variant)', '')}, long recipe (<= {m[2]} epochs, early stopping, constant lr)"
    m = re.match(r"(.+)_tlminit$", key)
    if m:
        return f"{dict(ROWS).get(m[1]) or row_label(m[1])}, warm-started from the cell's T-LM (tlm_init)".replace(" (variant)", "")
    m = re.match(r"(.+)_lpft$", key)
    if m:
        return f"{dict(ROWS).get(m[1]) or row_label(m[1])}, warm-started from the cell's T-LM, projection probe first (lpft)".replace(" (variant)", "")
    m = re.match(r"(F3[sc])_ad(P|PL)$", key)
    if m:
        return f"{m[1]} adapter on the frozen T-LM: {'projection only' if m[2] == 'P' else 'projection + LoRA'} at the horizon's block (head-split fit)"
    m = re.match(r"F3c_L(\d+)$", key)
    if m:
        return f"F3c@{m[1]}: Mimi vectors into GPT-2 block {m[1]}, fine-tuned"
    m = re.match(r"F3s_L(\d+)_A(\d+)_(insample|n1600b_mix|n1600b_folda)$", key)
    if m:
        return f"F3s@{m[1]}, audio block {m[2]}, state source {m[3]} (ablation)"
    m = re.match(r"F3s_L(\d+)_A(\d+)$", key)
    if m:
        return f"F3s@{m[1]}, audio block {m[2]} (depth sweep)"
    m = re.match(r"F1_f0init_devfit(_auc)?$", key)
    if m:
        return "F1 started as F0 (cannot-lose control)" + (", dev-AUC selected" if m[1] else "")
    m = re.match(r"(F[012])_devfit_n(\d+)(_auc)?$", key)
    if m:
        return f"{m[1]} fitted on {m[2]} held-out dialogues" + (", dev-AUC selected" if m[3] else "") + " (learning curve)"
    m = re.match(r"F3s_n(\d+)$", key)
    if m:
        return f"F3s fine-tuned on {m[1]} backbone dialogues (learning curve)"
    m = re.match(r"(F3[sc])_e(\d+)$", key)
    if m:
        return f"{m[1]}, up to {m[2]} epochs, early stopping, constant lr" + (" (epoch check)" if int(m[2]) != F3_LONG["epochs"] else " (long recipe)")
    return f"{key} (variant)"


def tables():
    cells = load_cells()
    if not cells:
        print("tables: no cell summaries under", f"{OUT_DIR}/cells")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    L = ["# exp7 -- fusion-depth ladder on the frozen matched audio model (train/audio fcall) and the frozen T-LM of each cell.",
         f"# F0 / F1 / F2 rows: heads fitted on the {'DEV split (400 dialogues held out from the backbones, early stopping on 100)' if HEAD_SPLIT == 'dev' else ('carved-out head set (800 dialogues the backbones never saw, early stopping on 200)' if HEAD_SPLIT == 'head' else 'train split')};"
         " the other fit appears as a '(superseded)' / '(control)' row where it exists (see backbone_train_vs_test.txt).",
         f"# F1 / F2 rows: model selected on the dev set by {'mean HEA at the matched ERC targets' if SELECT == 'hea' else 'frame AUC'} (SELECT); the"
         " '(control)' rows are the same training runs selected by the other criterion.",
         f"# Test = the {TEST_IDS} dialogues, turns >= 1 s; heads fitted on the train split ({TRAIN_IDS}), early stopping on {DEV_IDS}.",
         "# Cell = HEA at the matched ERC target: mean over seeds (sd over seeds) [95 % bootstrap CI over dialogues, seed 0]; MRA ms; PAR %;",
         "# '*' = the system's closest ERC is off the target by > 2 (budget not reachable on the threshold grid), the cell is not comparable.",
         f"# F1 / F2: K={K}, width={WIDTH}, layers={LAYERS}, <= {EPOCHS} epochs, patience {PATIENCE}, lr {LR}, seeds {SEEDS}.", ""]
    out = {"settings": {"K": K, "WIDTH": WIDTH, "LAYERS": LAYERS, "EPOCHS": EPOCHS, "SEEDS": SEEDS, "ERC_TARGETS": ERC_TARGETS}, "cells": {}}
    for (h, d), s in sorted(cells.items()):
        L.append(f"## h = {h} ms, ASR delay = {d} ms   ({s['dialogues']} dialogues, {s['turns']} turns)")
        L.append(f"{'system':40s} {'params':>8s} | " + " | ".join(f"ERC~{t:2d}: HEA (sd)  [CI]        MRA   PAR (ERC)" for t in ERC_TARGETS))
        out["cells"][cell_name(h, d)] = {}
        other = [r for r in OTHER_FIT_ROWS["dev" if HEAD_SPLIT == "head" else HEAD_SPLIT] if r[0] in s and main_key(s, r[0].split("_")[0]) != r[0]]
        controls = [(k if k not in ("F1_auc", "F2_auc") else main_key(s, k[:2]) + "_auc", lab) for k, lab in CONTROL_ROWS]
        controls = [(k, lab) for k, lab in controls if k in s and k not in dict(other)]
        known = {r for r, _ in ROWS + CONTROL_ROWS + other + controls} | {"F0_devfit", "F1_devfit", "F2_devfit", "F1_devfit_auc", "F2_devfit_auc", "F1_auc", "F2_auc"}
        known |= {f3_key(s, r) for r, _ in ROWS if r.startswith("F3")}   # the long run a main F3 row resolves to is that row, not a variant
        superseded = [(r, lab + " (3-epoch recipe, superseded)") for r, lab in ROWS if r.startswith("F3") and f3_key(s, r) != r and r in s]
        variants = sorted(k for k, v in s.items() if k not in known and isinstance(v, dict) and v and all(kk.isdigit() for kk in v))
        # (key, label, resolve): the main rows resolve (F0-F2 to the HEAD_SPLIT fit, F3 to the long run); every other row reads its key as is.
        # ladder.json keeps the main F3 row under its key AND under the long key it resolved to; the superseded 3-epoch run goes under <key>_short
        # (the recipe's name), so that comparison_f0_f1_f3 can show the two recipes side by side (fixed 19 Nov 2026: the superseded row
        # showed the long run's numbers and the long key was missing from the json).
        rows = [(r, lab, True) for r, lab in ROWS] + [(k, lab, False) for k, lab in controls + other] \
            + [(r, lab, False) for r, lab in superseded] + [(k, row_label(k), False) for k in variants]
        sup = {r for r, _ in superseded}
        for rung, label, resolve in rows:
            cols = []
            for t in ERC_TARGETS:
                r = rung_stats(s, rung, t, resolve=resolve)
                if r is None:
                    cols.append(" " * 44)
                    continue
                sd = f"({r['sd']:.1f})" if r["sd"] is not None else "     "
                star = "*" if abs(r["erc"] - t) > 2 else " "   # the budget is not reachable on the threshold grid (saturated probabilities)
                cols.append(f"       {r['hea']:5.1f}{star}{sd} [{r['lo']:4.1f},{r['hi']:4.1f}] {r['mra']:5.0f} {r['par']:5.1f} ({r['erc']:4.1f})")
                out["cells"][cell_name(h, d)].setdefault(rung + "_short" if not resolve and rung in sup else rung, {})[str(t)] = r
                if resolve and rung.startswith("F3") and f3_key(s, rung) != rung:
                    out["cells"][cell_name(h, d)].setdefault(f3_key(s, rung), {})[str(t)] = r
            params = rung_stats(s, rung, ERC_TARGETS[0], resolve=resolve)
            L.append(f"{label:40s} {('-' if params is None else ('%.2fM' % (params['params'] / 1e6) if params['params'] > 1e4 else str(params['params']))):>8s} | " + " | ".join(cols))
        L.append("")
    # summary matrices at the first two targets
    for t in ERC_TARGETS[:2]:
        L.append(f"## HEA at ERC~{t} by rung x cell")
        L.append(f"{'cell':14s} " + " ".join(f"{r:>8s}" for r, _ in ROWS) + "   F1-F0   F2-F1   best rung - best single")
        for (h, d), s in sorted(cells.items()):
            v = {r: rung_stats(s, r, t) for r, _ in ROWS}
            hea = {r: (v[r]["hea"] if v[r] and abs(v[r]["erc"] - t) <= 2 else float("nan")) for r in v}   # unreachable budget -> nan
            single = max(hea["audio"], hea["tlm"])
            best = max([hea[r] for r in ("F0", "F1", "F2", "F3s", "F3c") if v[r] and hea[r] == hea[r]] or [float("nan")])
            f8 = lambda x: f"{x:8.1f}" if x == x else f"{'*':>8s}"     # '*' = budget not reachable for that system
            f6 = lambda x: f"{x:+6.1f}" if x == x else f"{'*':>6s}"
            L.append(f"{cell_name(h, d):14s} " + " ".join(f8(hea[r]) for r, _ in ROWS)
                     + f"  {f6(hea['F1'] - hea['F0'])}  {f6(hea['F2'] - hea['F1'])}   {f6(best - single)}")
        L.append("")
    open(f"{OUT_DIR}/ladder_table.txt", "w").write("\n".join(L) + "\n")
    json.dump(out, open(f"{OUT_DIR}/ladder.json", "w"), indent=2)
    print("\n".join(L))


def learning_curve():
    """OUT_DIR/learning_curve.{txt,png}: HEA at ERC 15 vs the number of dialogues a fusion system learned from.  Heads: F1 / F2
    (and F0) fitted on HEAD_FIT_N held-out dialogues (rows *_devfit_n<N>; the plain *_devfit row = the split's full size: 400 of
    the dev split in r1, all of head_fit in r2) and, in r1, the train-split fit as the 4,200 (in-sample) reference.  Early fusion:
    F3s fine-tuned on EARLY_CURVE_N backbone dialogues (rows F3s_n<N>; the `early` run = all of backbone_train).  Mean (sd) over seeds."""
    import re
    import numpy as np
    from src.common.plotting import new_figure, save, style_axes
    full_head = len(ids_of(HEAD_FIT_IDS)) if HEAD_SPLIT == "head" and os.path.exists(HEAD_FIT_IDS) else 400
    bb_path = f"{SPLITS_DIR}/backbone_train.txt"
    full_bb = len(ids_of(bb_path)) if os.path.exists(bb_path) else 3200
    systems = ["F0", "F1", "F2", "F3s"]
    pts = {}   # (h, d) -> {n: {system: (mean, sd)}}
    def put(h, d, n, sys_, heas):
        pts.setdefault((h, d), {}).setdefault(n, {})[sys_] = (float(np.mean(heas)), float(np.std(heas)) if len(heas) > 1 else 0.0)
    for (h, d), s in sorted(load_cells().items()):
        for key, val in s.items():
            seeded = isinstance(val, dict) and val and all(k.isdigit() for k in val)
            m = re.match(r"(F[12])_devfit(?:_n(\d+))?$", key)
            if m and seeded:
                put(h, d, int(m[2]) if m[2] else full_head, m[1], [r["15"]["HEA"] for r in val.values()]); continue
            m = re.match(r"F3s(?:_n(\d+))?(_e\d+)?$", key)
            if m and seeded:
                n = int(m[1]) if m[1] else full_bb
                if m[2] or "F3s" not in pts.get((h, d), {}).get(n, {}) or f3_key(s, key[:-len(m[2])] if m[2] else key) == key:   # the long run wins over the 3-epoch one
                    put(h, d, n, "F3s", [r["15"]["HEA"] for r in val.values()])
                continue
            if key in ("F1", "F2") and seeded and HEAD_SPLIT != "train":
                put(h, d, 4200, key, [r["15"]["HEA"] for r in val.values()])
        for key, val in s.items():
            m = re.match(r"F0_devfit(?:_n(\d+))?$", key)
            if m and isinstance(val, dict) and "15" in val:
                put(h, d, int(m[1]) if m[1] else full_head, "F0", [val["15"]["HEA"]])
        if "F0" in s and isinstance(s["F0"], dict) and "15" in s["F0"] and HEAD_SPLIT != "train":
            put(h, d, 4200, "F0", [s["F0"]["15"]["HEA"]])
    if not pts:
        print("learning_curve: no held-out-fit or early_curve runs yet"); return
    L = ["# Learning curve of the fusion systems: HEA at ERC 15 (turns >= 1 s, 984 test dialogues) vs the number of dialogues the system",
         f"# learned from.  F0 / F1 / F2: heads fitted on N held-out dialogues ({'the dev split, last 100 stop' if HEAD_SPLIT == 'dev' else 'head_fit, head_stop stops'});",
         "# 4200 = heads fitted on the train split (in-sample, superseded, r1 only).  F3s: the T-LM fine-tuned with the audio state on N",
         f"# backbone_train dialogues ({full_bb} = the full `early` run; ids results/splits/backbone_train_n<N>_plus_dev.txt).  Mean (sd) over seeds.", "",
         f"{'cell':12s} {'dialogues':>9} " + " ".join(f"{sys_ + ' HEA (sd)':>14}" for sys_ in systems)]
    for (h, d), by_n in sorted(pts.items()):
        for n in sorted(by_n):
            L.append(f"{cell_name(h, d):12s} {n:9d} " + " ".join(
                f"{(f'{by_n[n][sys_][0]:5.1f} ({by_n[n][sys_][1]:.1f})' if sys_ in by_n[n] else '-'):>14}" for sys_ in systems))
        L.append("")
    open(f"{OUT_DIR}/learning_curve.txt", "w").write("\n".join(L) + "\n")
    fig, ax = new_figure(figsize=(6.5, 4))
    ticks = set()
    for (h, d), by_n in sorted(pts.items()):
        for sys_, ls in (("F1", "-"), ("F2", "--"), ("F3s", "-.")):
            ns = [n for n in sorted(by_n) if sys_ in by_n[n] and n != 4200]
            if len(ns) >= 2:
                ax.errorbar(ns, [by_n[n][sys_][0] for n in ns], yerr=[by_n[n][sys_][1] for n in ns], marker="o", ls=ls, capsize=3,
                            label=f"{sys_}, h {h} d {d}")
                ticks.update(ns)
                if sys_ == "F1" and full_head in by_n and "F0" in by_n[full_head]:
                    ax.axhline(by_n[full_head]["F0"][0], ls=":", lw=0.8, color=ax.lines[-1].get_color())
    if ticks:
        ax.set_xscale("log"); ax.set_xticks(sorted(ticks), [str(n) for n in sorted(ticks)])
    ax.set_xlabel("dialogues the system learned from"); ax.set_ylabel("HEA at ERC~15 (%)")
    ax.set_title(f"Learning curves (dotted: F0 fitted on {full_head})", fontsize=10); ax.legend(frameon=False, fontsize=7); style_axes(ax)
    save(fig, f"{OUT_DIR}/learning_curve.png")
    print("\n".join(L))


def training_curves():
    """OUT_DIR/training_curves_<rung>.png (F1, F2, F3s): the classic iteration curves of every saved run -- training loss (heads) /
    validation loss (F3s) and dev HEA at ERC 15 against the epoch (heads) or step (F3s), one thin line per seed, coloured by the
    number of dialogues the run learned from, a dot at the selected checkpoint.  Read from the run_<tag>.json histories, so no
    model is touched.  Convergence / overfitting of one run; data sufficiency is learning_curve()."""
    import re
    from src.common.plotting import new_figure, save, style_axes
    full_head = len(ids_of(HEAD_FIT_IDS)) if HEAD_SPLIT == "head" else HEAD_FIT_N
    specs = {"F1": (r"run_f1_devfit(?:_n(\d+))?_s(\d+)\.json$", "epoch", "train_loss", "training loss"),
             "F2": (r"run_f2_devfit(?:_n(\d+))?_s(\d+)\.json$", "epoch", "train_loss", "training loss"),
             "F3s": (rf"run_f3s_L{INJECT_BLOCK}_A6(?:_n(\d+))?_s(\d+)\.json$", "step", "loss", "validation loss")}
    for rung, (pat, xkey, lkey, lname) in specs.items():
        runs = {}   # (h, d) -> [(n, seed, history, best_x)]
        for h, d in CELLS:
            for f in sorted(glob.glob(f"{OUT_DIR}/cells/{cell_name(h, d)}/run_*.json")):
                m = re.search(pat, f)
                if not m:
                    continue
                r = json.load(open(f))
                hist = [e for e in r.get("history", []) if lkey in e]
                if not hist:
                    continue
                n = int(m[1]) if m[1] else (full_head if rung != "F3s" else len(ids_of(TLM_TRAIN_IDS)) - len(ids_of(DEV_IDS)))
                best_x = r.get("best_epoch") if rung != "F3s" else r.get("epoch")
                runs.setdefault((h, d), []).append((n, int(m[2]), hist, best_x))
        if not runs:
            continue
        cells = sorted(runs)
        fig, axes = new_figure(nrows=2, ncols=len(cells), figsize=(2.6 * len(cells), 5.2), sharex="col", squeeze=False)
        sizes = sorted({n for v in runs.values() for n, *_ in v})
        colors = {n: plt_color(i) for i, n in enumerate(sizes)}
        for j, (h, d) in enumerate(cells):
            for row, (ykey, yname) in enumerate(((lkey, lname), ("dev_hea_at" if rung != "F3s" else "hea_at", "dev HEA at ERC~15 (%)"))):
                ax = axes[row][j]
                for n, seed, hist, best_x in sorted(runs[(h, d)]):
                    xs = [e[xkey] for e in hist]
                    ys = [(e[ykey]["15"] if isinstance(e[ykey], dict) else e[ykey]) for e in hist]
                    ax.plot(xs, ys, lw=0.9, alpha=0.8, color=colors[n], label=f"{n} dialogues" if seed == 0 else None)
                    if best_x in xs:
                        ax.plot(best_x, ys[xs.index(best_x)], "o", ms=3, color=colors[n])
                    if row == 0 and "dev_loss" in hist[0]:   # heads trained since 13 Nov 2026 log the dev loss too: dashed, same colour
                        ax.plot(xs, [e["dev_loss"] for e in hist], lw=0.9, alpha=0.8, ls="--", color=colors[n],
                                label="dashed: dev loss" if (seed == 0 and n == sizes[0]) else None)
                if row == 0:
                    ax.set_title(f"h {h} ms, d {d} ms", fontsize=9)
                else:
                    ax.set_xlabel(xkey)
                if j == 0:
                    ax.set_ylabel(yname)
                style_axes(ax)
        axes[0][0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{SYSTEM_LABEL.get(rung, rung)}: {lname} and dev HEA against the {xkey}; dot = selected checkpoint", fontsize=10)
        save(fig, f"{OUT_DIR}/training_curves_{rung}.png")
        print(f"training_curves: {rung} {sum(len(v) for v in runs.values())} runs -> {OUT_DIR}/training_curves_{rung}.png")


def _epoch_runs(kind, long_only=False):
    """(h, d) -> {"short": [run records of the 3-epoch `early` run], "long": [records of the F3_LONG run]} for kind "F3s" / "F3c"."""
    import re
    base = f"f3s_L{INJECT_BLOCK}_A6" if kind == "F3s" else f"f3c_L{INJECT_BLOCK}"
    out = {}
    for h, d in (EPOCHS_CELLS or CELLS):
        cdir = f"{OUT_DIR}/cells/{cell_name(h, d)}"
        long = []
        for f in sorted(glob.glob(f"{cdir}/run_{base}_e*_s*.json")):   # every long cap that was run (e10 = the 14 Nov epoch check, e15 = the recipe since 18 Nov)
            long.append({**json.load(open(f)), "_E": int(re.search(r"_e(\d+)_s\d+\.json$", f)[1])})
        if not long:
            continue
        short = [json.load(open(f)) for f in sorted(glob.glob(f"{cdir}/run_{base}_s*.json"))]
        out[(h, d)] = {"short": short, "long": long}
    return out


def epoch_check():
    """OUT_DIR/epoch_check.txt: the 3-epoch `early` F3 runs against the F3_LONG runs of the same cells and seeds -- test HEA at the matched
    ERC targets (mean, sd over seeds), steps trained, the selected step, why training stopped, and the largest drop of the dev HEA between
    consecutive checks (an unstable fine-tune shows as a drop of several points)."""
    import statistics
    E = F3_LONG["epochs"]
    rows = []
    for kind in ("F3s", "F3c"):
        for (h, d), r in sorted(_epoch_runs(kind).items()):
            spe_cell = next((x.get("steps_per_epoch") for x in r["long"] + r["short"] if x.get("steps_per_epoch")), None)
            caps = sorted({x["_E"] for x in r["long"]})
            for lab, recs in [("3 epochs, linear lr (early)", r["short"])] + [(f"<= {c} epochs, early stop, constant lr", [x for x in r["long"] if x["_E"] == c]) for c in caps]:
                if not recs:
                    continue
                hea = {t: [x["test"][str(t)]["HEA"] for x in recs] for t in ERC_TARGETS}
                m = lambda v: f"{statistics.mean(v):5.1f} ({(statistics.pstdev(v) if len(v) > 1 else 0):.1f})"
                detail = []
                for x in recs:
                    hist = x["history"]
                    drops = [hist[i - 1]["hea"] - hist[i]["hea"] for i in range(1, len(hist))]
                    spe = x.get("steps_per_epoch") or spe_cell or (hist[1]["step"] - hist[0]["step"]) * 2   # pre-14 Nov records lack it
                    detail.append(f"s{x['seed']}: best {x['epoch']}/{hist[-1]['step']} steps ({hist[-1]['step'] / spe:.1f} ep, {x.get('stopped') or 'done'}), "
                                  f"max dev-HEA drop {max(drops) if drops else 0:.1f}")
                rows.append(f"{cell_name(h, d):10s} {kind:4s} {lab:38s} | " + " | ".join(f"ERC~{t}: {m(hea[t])}" for t in ERC_TARGETS)
                            + "\n" + "".join(f"{'':56s}  {x}\n" for x in detail))
    if not rows:
        return
    L = ["# Epoch check (14 Nov 2026): the F3 rungs retrained with F3_LONG = " + str(F3_LONG) + " at EPOCHS_CELLS, same data and seeds as the",
         "# 3-epoch `early` runs.  Test HEA at the matched ERC target: mean over seeds (sd).  Per seed: the selected step / the steps trained",
         "# (epochs), why training stopped (early_stop = patience exhausted, done = the epoch cap), and the largest drop of the dev HEA (mean",
         "# over the ERC targets) between consecutive dev checks: a drop of several points within one check is an unstable fine-tune.", ""] + rows
    open(f"{OUT_DIR}/epoch_check.txt", "w").write("\n".join(L) + "\n")
    print(f"epoch_check -> {OUT_DIR}/epoch_check.txt")


def epoch_curves():
    """OUT_DIR/training_curves_epochs_<F3s|F3c>.png: per EPOCHS_CELLS cell, training loss (solid, every 50 steps) and dev loss (dashed) on
    top, dev HEA at ERC 15 below, against the step: the 3-epoch `early` runs in grey, the F3_LONG runs coloured per seed, a dot at the
    selected checkpoint, dotted verticals at the epoch boundaries.  Overfitting = dev loss rising while the training loss falls;
    under-training = dev HEA still rising at the last check."""
    from src.common.plotting import new_figure, save, style_axes
    for kind in ("F3s", "F3c"):
        runs = _epoch_runs(kind)
        if not runs:
            continue
        cells = sorted(runs)
        fig, axes = new_figure(nrows=2, ncols=len(cells), figsize=(3.2 * len(cells), 5.6), sharex="col", squeeze=False)
        for j, (h, d) in enumerate(cells):
            spe = next((x.get("steps_per_epoch") for x in runs[(h, d)]["long"] if x.get("steps_per_epoch")), None)
            for which, recs in (("short", runs[(h, d)]["short"]), ("long", runs[(h, d)]["long"])):
                for x in recs:
                    col = "#9a9a9a" if which == "short" else plt_color(x["seed"])
                    lab = {"short": "3 epochs (early)", "long": f"long recipe (<= {x.get('_E', '?')} ep), seed {x['seed']}"}[which]
                    hist = x["history"]; xs = [e["step"] for e in hist]
                    tr = x.get("train_history") or []
                    if tr:
                        axes[0][j].plot([e["step"] for e in tr], [e["loss"] for e in tr], lw=0.8, alpha=0.7, color=col, label=lab if x["seed"] == 0 else None)
                    axes[0][j].plot(xs, [e["loss"] for e in hist], lw=1.0, ls="--", alpha=0.9, color=col, label=(None if tr else (lab if x["seed"] == 0 else None)))
                    ys = [e["hea_at"]["15"] for e in hist]
                    axes[1][j].plot(xs, ys, lw=1.0, alpha=0.9, color=col, marker=".", ms=3)
                    if x["epoch"] in xs:
                        axes[1][j].plot(x["epoch"], ys[xs.index(x["epoch"])], "o", ms=5, color=col, mfc="white")
            if spe:
                for ax in (axes[0][j], axes[1][j]):
                    for k in range(1, F3_LONG["epochs"] + 1):
                        ax.axvline(k * spe, color="#cccccc", lw=0.5, ls=":")
            axes[0][j].set_title(f"h {h} ms, d {d} ms", fontsize=9); axes[1][j].set_xlabel("step")
            style_axes(axes[0][j]); style_axes(axes[1][j])
        axes[0][0].set_ylabel("loss (solid = training, dashed = dev)"); axes[1][0].set_ylabel("dev HEA at ERC~15 (%)")
        axes[0][0].legend(frameon=False, fontsize=7)
        fig.suptitle(f"{SYSTEM_LABEL.get(kind, kind)}: 3-epoch runs (grey) vs the long recipe ({F3_LONG}); open dot = selected checkpoint, dotted = epoch boundaries", fontsize=9)
        save(fig, f"{OUT_DIR}/training_curves_epochs_{kind}.png")
        print(f"epoch_curves: {kind} -> {OUT_DIR}/training_curves_epochs_{kind}.png")

def records():
    """Completes the run_<tag>.json records of the fine-tuned T-LMs that were written before 14 Nov 2026 (no training loss, steps per
    epoch, planned steps or stop reason) from the run's train_log.jsonl under CELL_DIR, and copies the T-LM backbones' train_log.jsonl
    and best_val.json next to their tables (BACKBONE_TLM_OUT -> BACKBONE_TLM_DIRS/h<h>/{train_log,best_val}_d<d>.*), so that
    loss_curves() draws every training from results/ alone.  Cluster side (needs the output folders); touches no model; idempotent."""
    n_fill = n_copy = 0
    for f in sorted(glob.glob(f"{OUT_DIR}/cells/*/run_*.json")):
        rec = json.load(open(f))
        hist = rec.get("history") or []
        if rec.get("train_history") or not hist or "step" not in hist[0]:   # complete already, or a head (per-epoch history with both losses)
            continue
        cell, tag = f.split("/")[-2], os.path.basename(f)[len("run_"):-len(".json")]
        ev = train_log_events(f"{CELL_DIR}/{cell}/{tag}")
        if not ev:
            print(f"records: no training log for {cell}/{tag}")
            continue
        model_ev = next((e for e in ev if e.get("event") == "model"), {})
        rec.update(steps_per_epoch=model_ev.get("steps_per_epoch"), total_steps=model_ev.get("total_steps"),
                   stopped=next((e["event"] for e in ev if e.get("event") in ("early_stop", "done")), None),
                   train_history=[{k: e[k] for k in ("epoch", "step", "loss", "lr") if k in e} for e in ev if e.get("event") == "train"])
        json.dump(rec, open(f, "w"), indent=2)
        n_fill += 1
    for n, rdir in BACKBONE_TLM_DIRS.items():
        root = BACKBONE_TLM_OUT.get(n)
        for h, d in CELLS:
            for name, dst in (("train_log.jsonl", f"train_log_d{d}.jsonl"), ("best_val.json", f"best_val_d{d}.json")):
                src_file = f"{root}/h{h}/d{d}/{name}"
                if root and os.path.exists(src_file):
                    os.makedirs(f"{rdir}/h{h}", exist_ok=True)
                    shutil.copy(src_file, f"{rdir}/h{h}/{dst}")
                    n_copy += 1
    print(f"records: {n_fill} run records completed from their training logs, {n_copy} backbone log files copied")


def loss_curves():
    """OUT_DIR/loss_curves/<family>.png: ONE plain figure per training family (a run tag without its seed: f1_devfit, f3s_L6_A3,
    f3c_L0_e10, ...) and tlm_n<N>.png per T-LM backbone set of BACKBONE_TLM_DIRS -- training loss (solid; T-LMs: mean of the last
    50 steps) and dev loss (dashed) against the step (T-LMs) or the epoch (heads), one panel per cell, one colour per seed, a dot
    at the selected checkpoint, dotted verticals at the epoch boundaries.  The human check of every training: dashed rising while
    solid falls = over-fitting; both still falling at the end = under-training; seeds far apart = unstable.  The first 100 steps
    are left out of the y range (the initial drop would flatten the rest).  loss_curves/INDEX.txt lists the figures.  Read from the
    run records (stage `records` completes the old ones) and the copied backbone logs; no model is touched."""
    import re
    from src.common.plotting import new_figure, save, style_axes
    out = f"{OUT_DIR}/loss_curves"
    os.makedirs(out, exist_ok=True)
    labels = dict(ROWS + CONTROL_ROWS)
    fams = {}   # family -> {"label", "x": "step" | "epoch", "runs": {(h, d): [(seed, train_xy, dev_xy, best_x, steps_per_epoch)]}}
    for h, d in CELLS:
        for f in sorted(glob.glob(f"{OUT_DIR}/cells/{cell_name(h, d)}/run_*.json")):
            m = re.match(r"run_(.+)_s(\d+)\.json$", os.path.basename(f))
            if not m:
                continue
            fam, seed = m[1], int(m[2])
            r = json.load(open(f))
            hist = r.get("history") or []
            if not hist:
                continue
            if "step" in hist[0]:   # fine-tuned T-LM: dev loss per check, training loss per 50 steps
                tr = [(e["step"], e["loss"]) for e in r.get("train_history") or []]
                dev = [(e["step"], e["loss"]) for e in hist]
                best, spe, xname = r.get("epoch"), r.get("steps_per_epoch"), "step"
            else:   # head: per-epoch history with both losses
                tr = [(e["epoch"], e["train_loss"]) for e in hist if "train_loss" in e]
                dev = [(e["epoch"], e["dev_loss"]) for e in hist if "dev_loss" in e]
                best, spe, xname = r.get("best_epoch"), None, "epoch"
            fm = fams.setdefault(fam, {"label": f"{labels.get(r.get('rung')) or row_label(r.get('rung') or fam)} [{fam}]", "x": xname, "runs": {}})
            fm["runs"].setdefault((h, d), []).append((seed, tr, dev, best, spe))
    for n, rdir in BACKBONE_TLM_DIRS.items():   # the T-LM backbones, from the logs copied by `records`
        for h, d in CELLS:
            p = f"{rdir}/h{h}/train_log_d{d}.jsonl"
            if not os.path.exists(p):
                continue
            ev = last_run([json.loads(l) for l in open(p) if l.strip()])
            bv = f"{rdir}/h{h}/best_val_d{d}.json"
            best = json.load(open(bv)).get("step") if os.path.exists(bv) else None
            model_ev = next((e for e in ev if e.get("event") == "model"), {})
            fm = fams.setdefault(f"tlm_n{n}", {"label": f"T-LM backbone trained on {n:,} dialogues", "x": "step", "runs": {}})
            fm["runs"].setdefault((h, d), []).append((0, [(e["step"], e["loss"]) for e in ev if e.get("event") == "train"],
                                                      [(e["step"], e["loss"]) for e in ev if e.get("event") == "val" and "step" in e], best, model_ev.get("steps_per_epoch")))
    index = []
    for fam in sorted(fams):
        fm = fams[fam]
        cells = sorted(fm["runs"])
        fig, axes = new_figure(1, len(cells), figsize=(2.8 * len(cells), 3.4), squeeze=False)
        for j, (h, d) in enumerate(cells):
            ax = axes[0][j]
            ys = []
            for seed, tr, dev, best, spe in sorted(fm["runs"][(h, d)]):
                col = plt_color(seed)
                lo_x = 100 if fm["x"] == "step" else 0
                if tr:
                    ax.plot(*zip(*tr), lw=0.9, alpha=0.85, color=col, label=f"seed {seed}: training" if j == 0 else None)
                    ys += [y for x, y in tr if x >= lo_x]
                if dev:
                    ax.plot(*zip(*dev), lw=1.1, ls="--", alpha=0.95, color=col, marker="." if fm["x"] == "epoch" else None, ms=3,
                            label=f"seed {seed}: dev" if j == 0 else None)
                    ys += [y for x, y in dev if x >= lo_x]
                    dx = [x for x, _ in dev]
                    if best in dx:
                        ax.plot(best, dev[dx.index(best)][1], "o", ms=5, color=col, mfc="white")
                if spe:
                    for k in range(1, int(max(x for x, _ in (tr or dev)) // spe) + 1):
                        ax.axvline(k * spe, color="#cccccc", lw=0.5, ls=":")
            if ys:
                lo, hi = min(ys), max(ys)
                ax.set_ylim(lo - 0.08 * (hi - lo + 1e-6), hi + 0.08 * (hi - lo + 1e-6))
            ax.set_title(f"h {h} ms, d {d} ms", fontsize=9)
            ax.set_xlabel(fm["x"])
            style_axes(ax)
        axes[0][0].set_ylabel("loss (solid = training, dashed = dev)")
        axes[0][0].legend(frameon=False, fontsize=6, ncol=2)
        fig.suptitle(f"{fm['label']} -- training vs dev loss; open dot = selected checkpoint; dotted = epoch boundaries", fontsize=9)
        save(fig, f"{out}/{fam}.png")
        n_runs = sum(len(v) for v in fm["runs"].values())
        index.append(f"{fam}.png: {fm['label']} ({n_runs} runs, {len(cells)} cells)")
    open(f"{out}/INDEX.txt", "w").write("# One figure per training family: training loss (solid) vs dev loss (dashed) per cell and seed; "
                                        "dashed rising while solid falls = over-fitting, both still falling at the end = under-training.\n" + "\n".join(index) + "\n")
    print(f"loss_curves: {len(index)} figures -> {out}/")


def plt_color(i):
    import matplotlib.pyplot as plt
    return plt.rcParams["axes.prop_cycle"].by_key()["color"][i % 10]


def best_by_horizon(systems=None, name="best_by_horizon", labels=None, delays=None, mark=None, notes=None, intro=None):
    """OUT_DIR/<name>.md: one row per horizon (delays in BEST_TABLE_DELAYS), one column per system, HEA [95 % CI over dialogues]
    at each ERC target; the winner(s) in bold -- the best mean and every system whose CI overlaps the best system's CI (a tie the
    test set cannot resolve).  '*' = budget not reachable (ERC off by > 2).  Read from ladder.json.  `labels` (key -> column label),
    `delays`, `mark` ((h, d, key) -> a short suffix shown after the number, e.g. a training-state code), `notes` (lines appended) and
    `intro` (header lines) let comparison_table() reuse the table and its rendering."""
    import math
    cells = json.load(open(f"{OUT_DIR}/ladder.json"))["cells"]
    systems = systems or BEST_TABLE_SYSTEMS
    label = lambda s: (labels or {}).get(s) or SYSTEM_LABEL.get(s, s)   # noqa: E731
    png = {}   # (d, t) -> [(h, [text per system], [winner flag per system])] for the rendered version
    L = ["# Best system per horizon: HEA at the matched ERC target, mean over seeds, with a 95 % interval = mean +- sqrt(hw^2 + (1.96 sd)^2), where",
         "# hw is the half-width of seed 0's bootstrap CI over the 984 test dialogues and sd the spread over seeds (0 for single-seed systems):",
         "# test-set sampling and training randomness together.  **Bold** = the best mean and every system whose interval overlaps the best",
         "# system's interval (a tie the data cannot resolve).  '*' = budget not reachable (ERC off by > 2).",
         "# F3s / F3c are data-limited from 320 ms on (learning_curve_slopes.txt): their losses there are not a verdict on early fusion.", ""]
    if intro:
        L = list(intro) + [""]
    for d in (delays or BEST_TABLE_DELAYS):
        for t in map(str, ERC_TARGETS):
            L += [f"## ASR delay {d} ms, HEA at ERC~{t}", "", "| horizon | " + " | ".join(label(s) for s in systems) + " |",
                  "|---|" + "---|" * len(systems)]
            for h in sorted({hh for hh, dd in CELLS if dd == d}):
                c = cells.get(cell_name(h, d), {})
                vals = {}
                for s in systems:
                    r = c.get(s, {}).get(t)
                    if r and r.get("hea") is not None and abs(r["erc"] - int(t)) <= 2:
                        hw = math.sqrt(((r["hi"] - r["lo"]) / 2) ** 2 + (1.96 * (r.get("sd") or 0)) ** 2)
                        vals[s] = (r["hea"], r["hea"] - hw, r["hea"] + hw)
                if not vals:
                    continue
                best = max(vals, key=lambda s: vals[s][0])
                winners = {s for s, (m, lo, hi) in vals.items() if s == best or hi >= vals[best][1]}
                row = []
                for s in systems:
                    if s not in vals:
                        row.append("*" if c.get(s, {}).get(t) else "-")   # budget not reachable | system not trained in this cell
                    else:
                        m, lo, hi = vals[s]
                        txt = f"{m:.1f} [{lo:.1f}, {hi:.1f}]"
                        txt = f"**{txt}**" if s in winners else txt
                        row.append(txt + (f" {mark(h, d, s)}" if mark and mark(h, d, s) else ""))
                L.append(f"| {h} ms | " + " | ".join(row) + " |")
                png.setdefault((d, t), []).append((h, [x.replace("**", "") for x in row], [s in winners for s in systems]))
            L.append("")
    if notes:
        L += list(notes)
    open(f"{OUT_DIR}/{name}.md", "w").write("\n".join(L) + "\n")
    # the same table rendered (bold winners visible everywhere): one block per (delay, ERC target)
    from src.common.plotting import new_figure, save
    blocks = sorted(png, key=lambda b: (b[0], list(map(str, ERC_TARGETS)).index(b[1])))   # ERC 25, 15, 10 like the tables
    fig, axes = new_figure(nrows=len(blocks), figsize=(1.6 + 1.9 * len(systems), 0.45 * sum(len(png[b]) + 2 for b in blocks)), squeeze=False)
    for ax, (d, t) in zip(axes[:, 0], blocks):
        ax.axis("off")
        rows = png[(d, t)]
        tab = ax.table(cellText=[[f"{h} ms"] + txt for h, txt, _ in rows], colLabels=["horizon"] + [label(s) for s in systems],
                       loc="center", cellLoc="center")
        tab.auto_set_font_size(False); tab.set_fontsize(8); tab.scale(1, 1.3)
        for j in range(len(systems) + 1):
            tab[0, j].set_text_props(weight="bold"); tab[0, j].set_facecolor("#e8e8e8")
        for i, (_, _, flags) in enumerate(rows, start=1):
            for j, w in enumerate(flags, start=1):
                if w:
                    tab[i, j].set_text_props(weight="bold"); tab[i, j].set_facecolor("#dbe9f6")
        ax.set_title(f"ASR delay {d} ms, HEA at ERC~{t}  (bold / shaded = best or tied with the best, 95 % intervals)", fontsize=9)
    save(fig, f"{OUT_DIR}/{name}.png")
    print(f"{name} -> {OUT_DIR}/{name}.{{md,png}}")


def training_state(cell, family):
    """Training-state codes of one run family in one cell, from its run records (run_<family>_s<seed>.json): U = under-trained by the
    selection metric (the selected checkpoint, best dev HEA, is one of the last two dev checks), O = over-fitting by the loss (the dev loss
    rose by > 3 % from its minimum while training went on), S = seed-unstable (test HEA sd over seeds > 2 at ERC 15), C = none of these
    (stopped by patience, best checkpoint before the last two checks, dev loss flat).  U and O together = the ranking metric still improves
    while the loss already over-fits (calibration drifts): a higher cap adds little.  Returns (codes, per-seed detail)."""
    import numpy as np
    recs = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT_DIR}/cells/{cell}/run_{family}_s*.json"))]
    if not recs:
        return "", ""
    n_end = n_rise = 0
    for r in recs:
        hist = r.get("history") or []
        if hist and "step" in hist[0]:   # fine-tuned T-LM: dev checks every eval_every steps
            xs, dev = [e["step"] for e in hist], [e["loss"] for e in hist]
            at_end = r.get("epoch") in xs[-2:]
        else:   # head: per-epoch history, best_epoch / epochs_run
            xs, dev = [e["epoch"] for e in hist], [e.get("dev_loss") for e in hist if e.get("dev_loss") is not None]
            at_end = r.get("best_epoch") is not None and r.get("best_epoch") >= (r.get("epochs_run") or 0)   # only when the epoch cap was hit
        rise = len(dev) >= 4 and (i := int(np.argmin(dev))) <= len(dev) - 3 and (dev[-1] - dev[i]) / max(dev[i], 1e-9) > 0.03
        n_rise += rise
        n_end += at_end
    heas = [r["test"]["15"]["HEA"] for r in recs if "15" in r.get("test", {})]
    sd = float(np.std(heas)) if len(heas) > 1 else 0.0
    codes = ("U" if n_end * 2 >= len(recs) else "") + ("O" if n_rise * 2 >= len(recs) else "") + ("S" if sd > 2 else "")
    codes = codes or "C"
    detail = f"{n_end}/{len(recs)} seeds selected one of the last two checks, {n_rise}/{len(recs)} with a rising dev loss, seed sd {sd:.1f}"
    return codes, detail


def comparison_table():
    """OUT_DIR/comparison_f0_f1_f3.{md,png}: the winner table (best_by_horizon's rule: best mean in bold with every system whose combined
    95 % interval overlaps it) for COMPARISON_SYSTEMS at COMPARISON_DELAYS -- F0, F1 and several F3s / F3c configurations side by side --
    with a training-state code after every number (training_state: U under-trained, O over-fitting, S seed-unstable, C converged) and,
    below the tables, what each code means, which cells carry it and the fix.  Human-readable summary for the fusion decision (18 Nov 2026)."""
    systems = [k for k, _, _ in COMPARISON_SYSTEMS]
    labels = {k: lab for k, lab, _ in COMPARISON_SYSTEMS}
    fam = {k: f for k, _, f in COMPARISON_SYSTEMS}
    state = {}   # (h, d, key) -> (codes, detail)
    for h, d in CELLS:
        if d not in COMPARISON_DELAYS:
            continue
        for k in systems:
            state[(h, d, k)] = training_state(cell_name(h, d), fam[k].format(L=ADAPTER_BLOCK.get(h, 6))) if fam[k] else ("", "")   # {L} = the horizon's adapter block
    mark = lambda h, d, k: (state.get((h, d, k)) or ("", ""))[0]   # noqa: E731
    intro = ["# F0 / F1 / F3s / F3c side by side: HEA at the matched ERC target (mean over 3 seeds; F0 has none), 95 % interval = test-set",
             "# bootstrap over dialogues + seed spread combined.  **Bold** = best mean and every system whose interval overlaps it (a tie).",
             "# '*' = budget not reachable, '-' = not trained in this cell.  The letter after a number is the TRAINING STATE of that system in that cell:",
             "#   U = under-trained by the selection metric: the selected checkpoint (best dev HEA) is one of the last two dev checks",
             "#       -> fix: more epochs (the long recipe: constant lr, early stopping, higher cap), then re-compare",
             "#   O = over-fitting by the loss: the dev loss rose > 3 % above its minimum while training went on (the training loss kept falling)",
             "#       -> the selected checkpoint (dev HEA) sits before or at the start of the rise; to gain more: stop earlier / lower lr / regularise",
             "#          the audio projection / more data -- not more epochs",
             "#   UO = both: dev HEA still improves at the cap while the dev loss already rises (the ranking improves, the calibration drifts)",
             "#       -> a higher cap may add a little; regularisation or more data is the safer lever",
             "#   S = seed-unstable: the three seeds' test HEA spread (sd) > 2 points -> fix: more seeds before any claim; for F3s also train and test",
             "#       on states of the SAME audio model (now: fold models for training, bb3200 for test; the state spaces are not interchangeable)",
             "#   C = converged: stopped by patience, best checkpoint before the last two checks, dev loss flat -> the remaining gap is data / model",
             "# Codes combine (US = under-trained and unstable).  F0 is a logistic regression (no epochs): no code.",
             f"# Columns: {'; '.join(f'{lab} = {k}' for k, lab, _ in COMPARISON_SYSTEMS)}.  L = GPT-2 block that receives the audio (0 = input),",
             "# A = audio-model block the state comes from (6 = final), 3 ep = the 3-epoch linear-decay recipe, long = F3_LONG (" + str(F3_LONG) + ")."]
    notes = ["## Training state per system and horizon (delay 0), with the per-seed counts behind the code", ""]
    for k in systems:
        if not fam[k]:
            continue
        notes.append(f"- **{labels[k]}**")
        for h, d in CELLS:
            if d in COMPARISON_DELAYS and state.get((h, d, k), ("", ""))[0]:
                codes, detail = state[(h, d, k)]
                notes.append(f"  - {h} ms: {codes} ({detail})")
    notes += ["", "## Caveats that no code captures", "",
              "- F3s trains on out-of-fold audio states (fold models) and is tested on the bb3200 model's states; F3c (fixed Mimi vectors) has no such mismatch.",
              "- The heads F1 / F2 fitted before 13 Nov 2026 logged no dev loss, so O cannot be detected for them; their patience rule (2 epochs on dev HEA) still applies.",
              "- At 240 ms every head saturates below the 0.01 threshold floor: the ERC 25 column is starred / not comparable there.",
              "- F3s / F3c were data-limited from 320 ms on in the 3-epoch learning curve (learning_curve_slopes.txt); with the long recipe this is to be re-checked.",
              "- The two 3-epoch F3s rows at L0 differ only in the audio block (A6 = final state, A3 = middle block); L6/A3 is the depth-sweep winner at 480 / 640 ms.",
              "- 'T-LM init' columns (tlm_init.txt): the fine-tune starts from the cell's T-LM, which was trained on the same 3,200 dialogues -- its text side is"
              " in-sample during the fine-tune, so the audio input gets a weaker training signal than it would on fresh data; a step-0 dev check makes the T-LM itself a checkpoint candidate.",
              "- 'T-LM init + probe' (lpft, tlm_init.txt): the same start with a projection-only probe first and one rate for everything after it; the caveat above still applies.",
              "- 'adapter P / PL' (adapter.txt): the frozen T-LM with the projection (P) or projection + LoRA (PL) at the horizon's block, fitted on the HEAD split like F1"
              " (nothing in-sample, ~0.8-1.4 M trainable parameters); the F3c columns are full fine-tunes of 124 M parameters on the train split."]
    best_by_horizon(systems, "comparison_f0_f1_f3", labels=labels, delays=COMPARISON_DELAYS, mark=mark, notes=notes, intro=intro)


def backbone_curve():
    """OUT_DIR/backbone_learning_curve.{txt,png}: the backbones' own data-sufficiency check -- HEA at the matched ERC targets of the
    T-LM (per cell: BACKBONE_TLM_DIRS, tables results/<dir>/h<h>/epa_metrics_tlm_d<d>_test1000_h<h>.json) and of the audio model
    (per horizon: BACKBONE_AUDIO_TAGS, results/audio_matched/epa_metrics_audio_<tag>_test1000_h<h>.json) against the number of
    training dialogues.  Single training seed per point; the audio 1,600 point is the mean of the two fold models.  A flat curve
    from N on says the backbone could spare the dialogues above N for the heads and fine-tunes.  Missing tables are skipped."""
    import statistics
    from src.common.metrics import matched_rows
    from src.common.plotting import new_figure, save, style_axes
    targets = list(ERC_TARGETS)
    tlm, aud = {}, {}   # (h, d) -> {n: {t: hea}};  h -> {n: {t: hea}}
    for h, d in CELLS:
        for n, root in sorted(BACKBONE_TLM_DIRS.items()):
            p = f"{root}/h{h}/epa_metrics_tlm_d{d}_test1000_h{h}.json"
            if os.path.exists(p):
                m = matched_rows(json.load(open(p))["rows"], targets)
                tlm.setdefault((h, d), {})[n] = {t: (m[t]["HEA"], m[t]["ERC"]) for t in targets}
    for h in sorted({h for h, _ in CELLS}):
        for n, tags in sorted(BACKBONE_AUDIO_TAGS.items()):
            vals = []
            for tag in tags:
                p = f"results/audio_matched/epa_metrics_audio_{tag}_test1000_h{h}.json"
                if os.path.exists(p):
                    m = matched_rows(json.load(open(p))["rows"], targets)
                    vals.append({t: (m[t]["HEA"], m[t]["ERC"]) for t in targets})
            if vals:
                aud.setdefault(h, {})[n] = {t: (statistics.mean(v[t][0] for v in vals), statistics.mean(v[t][1] for v in vals)) for t in targets}
    if not tlm and not aud:
        print("backbone_curve: no backbone tables yet"); return
    L = ["# Backbone learning curves: HEA at the matched ERC target (the nearest sweep row; '*' = its ERC is off by > 2) against the number of",
         "# training dialogues.  T-LM: one model per (h, d) and size, from the tables in BACKBONE_TLM_DIRS.  Audio: one multi-horizon model per",
         "# size (BACKBONE_AUDIO_TAGS; 1,600 = mean of the two fold models), head of h.  One training seed per point: differences of 1-2 points",
         "# are within training noise (round 1 vs the clean round moved the T-LM by 0-3 points).  Test set = the 1,000-dialogue tables.", ""]
    def fmt(v, t):
        return f"{v[0]:.1f}" if abs(v[1] - t) <= 2 else "*"
    for t in targets:
        L.append(f"## HEA at ERC~{t}")
        sizes = sorted({n for v in tlm.values() for n in v} | {n for v in aud.values() for n in v})
        L.append(f"{'backbone':12} {'cell':10} " + " ".join(f"{n:>7}" for n in sizes))
        for (h, d), by_n in sorted(tlm.items()):
            L.append(f"{'T-LM':12} {cell_name(h, d):10} " + " ".join(f"{fmt(by_n[n][t], t) if n in by_n else '-':>7}" for n in sizes))
        for h, by_n in sorted(aud.items()):
            L.append(f"{'audio':12} {f'h{h}':10} " + " ".join(f"{fmt(by_n[n][t], t) if n in by_n else '-':>7}" for n in sizes))
        L.append("")
    open(f"{OUT_DIR}/backbone_learning_curve.txt", "w").write("\n".join(L) + "\n")
    t = FIGURE_ERC
    fig, axes = new_figure(ncols=2, figsize=(10, 3.8), squeeze=False)
    ax = axes[0][0]
    for (h, d), by_n in sorted(tlm.items()):
        ns = [n for n in sorted(by_n) if abs(by_n[n][t][1] - t) <= 2]
        if len(ns) >= 2:
            ax.plot(ns, [by_n[n][t][0] for n in ns], marker="o", ls="-" if d == 0 else "--", label=f"h {h}, d {d}")
    ax.set_title("T-LM (one model per cell)", fontsize=10)
    ax = axes[0][1]
    for h, by_n in sorted(aud.items()):
        ns = [n for n in sorted(by_n) if abs(by_n[n][t][1] - t) <= 2]
        if len(ns) >= 2:
            ax.plot(ns, [by_n[n][t][0] for n in ns], marker="o", label=f"h {h}")
    ax.set_title("audio model (multi-horizon, head of h)", fontsize=10)
    for ax in axes[0]:
        ticks = sorted({int(x) for line in ax.get_lines() for x in line.get_xdata()})
        if ticks:
            ax.set_xscale("log"); ax.set_xticks(ticks, [str(n) for n in ticks]); ax.minorticks_off()
        ax.set_xlabel("training dialogues"); ax.set_ylabel(f"HEA at ERC~{t} (%)"); ax.legend(frameon=False, fontsize=7); style_axes(ax)
    fig.suptitle("Backbone learning curves (single training seed per point)", fontsize=10)
    save(fig, f"{OUT_DIR}/backbone_learning_curve.png")
    print(f"backbone_curve -> {OUT_DIR}/backbone_learning_curve.{{txt,png}}")


def learning_curve_slopes():
    """OUT_DIR/learning_curve_slopes.txt: the data-sufficiency verdict, one line per (cell, system, ERC target) -- HEA (sd over seeds) at
    every training-set size, the change per doubling of the data, the half-width of the full run's 95 % CI over dialogues, and a
    verdict: RISING = monotone and the last doubling gains more than max(1 point, 2 seed sd); rising? = the last doubling gains more
    than max(0.5, seed sd); falling = lost more than max(1, 2 sd) overall; flat otherwise.  Read from ladder.json."""
    import math
    cells = json.load(open(f"{OUT_DIR}/ladder.json"))["cells"]
    full_head = len(ids_of(HEAD_FIT_IDS)) if HEAD_SPLIT == "head" else HEAD_FIT_N
    full_f3 = len(ids_of(TLM_TRAIN_IDS)) - len(ids_of(DEV_IDS)) if TLM_TRAIN_IDS else len(ids_of(TRAIN_IDS))
    L = ["# Data sufficiency: test HEA against the number of dialogues a fusion system learned from (heads: head-set fit sizes, full = "
         f"{full_head}; F3s: backbone_train fine-tune sizes, full = {full_f3}).  Mean (sd over seeds); 'per doubling' = HEA change per",
         "# doubling of the data between consecutive sizes; CI+- = half-width of the 95 % bootstrap CI over dialogues of the full run (seed 0).",
         "# RISING = monotone and the last doubling gains > max(1, 2 sd); rising? = last doubling gains > max(0.5, sd); falling = lost > max(1, 2 sd); flat otherwise.",
         f"{'cell':10} {'system':6} {'ERC':>3} | {'HEA by dialogues (sd)':50} | {'per doubling':>14} {'CI+-':>5}  verdict"]
    verdicts = {}
    for cell, c in cells.items():
        for rung in ("F1", "F2", "F3s"):
            prefix, full = (f"{rung}_devfit_n", full_head) if rung != "F3s" else ("F3s_n", full_f3)
            s = {}
            for k, r in c.items():
                n = full if k == rung else (int(k[len(prefix):]) if k.startswith(prefix) and k[len(prefix):].isdigit() else None)
                if n:
                    s[n] = r
            if len(s) < 2:
                continue
            for t in map(str, ERC_TARGETS):
                pts = [(n, r[t]["hea"], r[t].get("sd") or 0, r[t]) for n, r in sorted(s.items())
                       if r.get(t) and r[t].get("hea") is not None and abs(r[t]["erc"] - int(t)) <= 2]
                if len(pts) < 2:
                    continue
                ns, ys = [p[0] for p in pts], [p[1] for p in pts]
                slopes = [(ys[i + 1] - ys[i]) / math.log2(ns[i + 1] / ns[i]) for i in range(len(ys) - 1)]
                sd = max(p[2] for p in pts); ci = (pts[-1][3]["hi"] - pts[-1][3]["lo"]) / 2; total = ys[-1] - ys[0]
                if all(x > 0 for x in slopes) and slopes[-1] > max(1.0, 2 * sd):
                    v = "RISING"
                elif slopes[-1] > max(0.5, sd) and total > 0:
                    v = "rising?"
                elif total < -max(1.0, 2 * sd):
                    v = "falling"
                else:
                    v = "flat"
                verdicts[v] = verdicts.get(v, 0) + 1
                L.append(f"{cell:10} {rung:6} {t:>3} | {' '.join(f'{n}:{y:.1f}({d:.1f})' for n, y, d, _ in pts):50} | "
                         f"{' '.join(f'{x:+.1f}' for x in slopes):>14} {ci:5.1f}  {v}")
    L.append("# verdicts: " + ", ".join(f"{k} {v}" for k, v in sorted(verdicts.items())))
    open(f"{OUT_DIR}/learning_curve_slopes.txt", "w").write("\n".join(L) + "\n")
    print(f"learning_curve_slopes -> {OUT_DIR}/learning_curve_slopes.txt ({L[-1][2:]})")


def focus_curves():
    """OUT_DIR/learning_curve_<rung>_h<h>_erc<t>.png for every (rung, h, t) in FOCUS_CURVES: the data-sufficiency figure for the outline --
    ONE system, ONE horizon, ONE ERC target: test HEA (mean, sd over seeds) against the number of dialogues the system learned from,
    one panel per ASR delay, with F0 (full head set) dotted and the best single stream dashed as references.  Heads: rows
    <rung>_devfit_n<N> + <rung>_devfit (full head set); F3s: F3s_n<N> + F3s (full backbone_train).  Read from ladder.json."""
    from src.common.plotting import new_figure, save, style_axes
    cells = json.load(open(f"{OUT_DIR}/ladder.json"))["cells"]
    full_head = len(ids_of(HEAD_FIT_IDS)) if HEAD_SPLIT == "head" else HEAD_FIT_N
    full_f3 = len(ids_of(TLM_TRAIN_IDS)) - len(ids_of(DEV_IDS)) if TLM_TRAIN_IDS else len(ids_of(TRAIN_IDS))
    for rung, h, t in FOCUS_CURVES:
        t = str(t)
        delays = sorted({d for hh, d in CELLS if hh == h})
        if not delays:
            continue
        fig, axes = new_figure(ncols=len(delays), figsize=(4.4 * len(delays), 3.6), sharey=True, squeeze=False)
        for ax, d in zip(axes[0], delays):
            c = cells.get(cell_name(h, d), {})
            prefix, full = (f"{rung}_devfit_n", full_head) if rung in ("F1", "F2") else (f"{rung}_n", full_f3)   # ladder keys: F1 (full), F1_devfit_n200, ...
            pts = {}
            for key, r in c.items():
                n = full if key == rung else (int(key[len(prefix):]) if key.startswith(prefix) and key[len(prefix):].isdigit() else None)
                if n and r.get(t) and r[t].get("hea") is not None:
                    pts[n] = (r[t]["hea"], r[t].get("sd") or 0)
            ns = sorted(pts)
            if ns:
                ax.errorbar(ns, [pts[n][0] for n in ns], yerr=[pts[n][1] for n in ns], marker="o", capsize=3, color=FAMILY_COLOR[system_family(rung)],
                            label=f"{SYSTEM_LABEL.get(rung, rung)} (mean, sd over seeds)")
                for n in ns:
                    ax.annotate(f"{pts[n][0]:.1f}", (n, pts[n][0]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
            if rung != "F0" and c.get("F0", {}).get(t, {}).get("hea") is not None:
                ax.axhline(c["F0"][t]["hea"], ls=":", color="#9ecae1", lw=1.2, label=f"F0 logit head ({full_head} dialogues)")
            single = max((c.get(s, {}).get(t, {}).get("hea") or 0, s) for s in ("audio", "tlm"))
            if single[0]:
                ax.axhline(single[0], ls="--", color=FAMILY_COLOR["single"], lw=1.2, label=f"best single stream ({SYSTEM_LABEL[single[1]]})")
            ax.set_xscale("log"); ax.set_xticks(ns, [str(n) for n in ns]); ax.minorticks_off()
            ax.set_ylim(0, max([p[0] for p in pts.values()] + [single[0]]) * 1.25 if pts else None)
            ax.set_title(f"h = {h} ms, ASR delay {d} ms", fontsize=10); ax.set_xlabel("dialogues the head learned from" if rung in ("F1", "F2") else "dialogues fine-tuned on")
            style_axes(ax)
        axes[0][0].set_ylabel(f"test HEA at ERC~{t} (%)"); axes[0][0].legend(frameon=False, fontsize=7, loc="lower right")
        save(fig, f"{OUT_DIR}/learning_curve_{rung}_h{h}_erc{t}.png")
        print(f"focus_curves -> {OUT_DIR}/learning_curve_{rung}_h{h}_erc{t}.png")


def f0_vs_f1():
    """OUT_DIR/f0_vs_f1.png: the two reportable heads side by side -- HEA of audio only, T-LM only, F0 and F1 as grouped bars over the
    horizon, one column per ASR delay, one row per ERC target (bars: 95 % bootstrap CI over dialogues, seed 0; F1 = mean over seeds).
    Read from ladder.json (tables stage)."""
    import numpy as np
    from src.common.plotting import new_figure, save, style_axes
    cells = json.load(open(f"{OUT_DIR}/ladder.json"))["cells"]
    delays = sorted({d for _, d in CELLS}); horizons = sorted({h for h, _ in CELLS}); targets = [str(t) for t in ERC_TARGETS]
    systems = [("audio", FAMILY_COLOR["single"], "//"), ("tlm", FAMILY_COLOR["single"], ""), ("F0", "#9ecae1", ""), ("F1", FAMILY_COLOR["head"], "")]
    fig, axes = new_figure(nrows=len(targets), ncols=len(delays), figsize=(4.2 * len(delays), 2.9 * len(targets)), sharex=True, squeeze=False)
    w = 0.8 / len(systems)
    for j, d in enumerate(delays):
        for i, t in enumerate(targets):
            ax = axes[i][j]
            for k, (sys_, color, hatch) in enumerate(systems):
                xs, ys, err = [], [], []
                for x, h in enumerate(horizons):
                    r = cells.get(cell_name(h, d), {}).get(sys_, {}).get(t)
                    if r and r.get("hea") is not None and abs(r["erc"] - int(t)) <= 2:   # same comparability rule as the table's '*'
                        xs.append(x + (k - (len(systems) - 1) / 2) * w); ys.append(r["hea"])
                        err.append([max(r["hea"] - r["lo"], 0), max(r["hi"] - r["hea"], 0)])   # the CI is seed 0's, the bar the seed mean
                if xs:
                    ax.bar(xs, ys, w, color=color, hatch=hatch, edgecolor="white", lw=0.5, yerr=np.array(err).T, capsize=2,
                           error_kw={"lw": 0.7}, label=SYSTEM_LABEL[sys_] if (i, j) == (0, 0) else None)
            ax.set_xticks(range(len(horizons)), [str(h) for h in horizons])
            if i == len(targets) - 1:
                ax.set_xlabel("horizon (ms)")
            if j == 0:
                ax.set_ylabel(f"HEA at ERC~{t} (%)")
            if i == 0:
                ax.set_title(f"ASR delay {d} ms", fontsize=10)
            style_axes(ax)
    axes[0][0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("F0 vs F1 against the single streams (bars: 95 % CI over dialogues; missing bar = budget not reachable)", fontsize=10)
    save(fig, f"{OUT_DIR}/f0_vs_f1.png")
    print(f"f0_vs_f1 -> {OUT_DIR}/f0_vs_f1.png")


# ----------------------------------------------------------------------------- summary figures (CPU)
FAMILY_COLOR = {"single": "#6e6e6e", "head": "#1f77b4", "early": "#d62728"}   # grey = one stream, blue = frozen head, red = fine-tuned LM
SYSTEM_LABEL = {"audio": "audio only", "tlm": "T-LM only", "F0": "F0 logit head", "F1": "F1 state MLP", "F2": "F2 window transformer",
                "F3s": "F3s: audio state in LM", "F3c": "F3c: codec in LM"}


def system_family(key):
    return "single" if key in ("audio", "tlm") else ("early" if key.startswith("F3") else "head")


def depth_label(key):
    import re
    m = re.match(r"F3s_L(\d+)_A(\d+)$", key)
    return f"F3s: audio block {m[2]} state into LM block {m[1]}" if m else SYSTEM_LABEL.get(key, key)


def summary():
    import re
    import numpy as np
    from matplotlib import colors as mcolors
    from src.common.plotting import new_figure, save, style_axes
    cells = load_cells()
    if not cells:
        print("summary: no cells"); return
    t = FIGURE_ERC
    order = sorted(cells, key=lambda c: (c[1], c[0]))                       # by delay, then horizon
    names = [f"{h} ms\nd {d}" for h, d in order]

    def ok(s, key):
        v = rung_stats(s, key, t, resolve=key in ("F0", "F1", "F2"))
        return v if v and abs(v["erc"] - t) <= 2 else None

    def candidates(s):
        keys = ["audio", "tlm", "F0", "F1", "F2", "F3s", "F3c"] + sorted(k for k in s if re.match(r"F3s_L\d+_A\d+$", k))
        return {k: ok(s, k) for k in keys if ok(s, k)}

    # (1) single streams vs horizon, both delays
    fig, axes = new_figure(1, 2, figsize=(10, 4), sharey=False)
    for ax, tt in zip(axes, (15, 25)):
        hs = sorted({h for h, _ in cells})
        for key, lab, ls in (("audio", "audio only (matched model)", "-"), ("tlm", "T-LM only, ASR delay 0", "-"), ("tlm", "T-LM only, ASR delay 720 ms", "--")):
            d = 720 if "720" in lab else 0
            ys = [rung_stats(cells[(h, d)], key, tt)["hea"] if (h, d) in cells else np.nan for h in hs]
            ax.plot(hs, ys, marker="o", ls=ls, color=("#6e6e6e" if key == "audio" else "#1f77b4"), label=lab)
        ax.set_xscale("log"); ax.set_xticks(hs, [str(h) for h in hs]); ax.minorticks_off(); ax.set_xlabel("horizon (ms)"); ax.set_ylabel(f"HEA at ERC~{tt} (%)")
        ax.set_title(f"The two streams alone (ERC~{tt})"); style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, f"{OUT_DIR}/summary_single_streams.png")

    # (2) best system per cell: one box per cell, rows = ASR delay, columns = horizon
    from matplotlib.patches import FancyBboxPatch
    short = lambda k: depth_label(k).replace("F3s: audio block ", "F3s: audio blk ").replace(" state into LM block ", " -> LM blk ")
    hs = sorted({h for h, _ in cells}); ds = sorted({d for _, d in cells})
    fig, ax = new_figure(figsize=(2.9 * len(hs) + 0.6, 2.1 * len(ds) + 1.2))
    ax.set_xlim(-0.55, len(hs) - 0.45); ax.set_ylim(-0.2, len(ds) + 0.2); ax.axis("off")
    best_rows = []
    for c in order:
        h, d = c; i, j = hs.index(h), len(ds) - 1 - ds.index(d)
        cand = candidates(cells[c])
        ranked = sorted(cand.items(), key=lambda kv: -kv[1]["hea"])
        (k1, v1), (k2, v2) = ranked[0], ranked[1]
        single = max(v["hea"] for k, v in cand.items() if k in ("audio", "tlm"))
        ax.add_patch(FancyBboxPatch((i - 0.47, j + 0.05), 0.94, 0.9, boxstyle="round,pad=0.01", fc=FAMILY_COLOR[system_family(k1)], ec="none", alpha=0.92))
        ax.text(i, j + 0.83, f"h = {h} ms, ASR delay {d} ms", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
        ax.text(i, j + 0.60, short(k1), ha="center", va="center", fontsize=8, color="white", wrap=True)
        ax.text(i, j + 0.38, f"HEA {v1['hea']:.1f}   (+{v1['hea'] - single:.1f} vs best stream)", ha="center", va="center", fontsize=8, color="white")
        ax.text(i, j + 0.17, f"runner-up: {short(k2)} {v2['hea']:.1f}", ha="center", va="center", fontsize=6.8, color="white", alpha=0.9)
        best_rows.append((c, k1, v1["hea"], k2, v2["hea"], single))
    for fam, lab in (("single", "one stream alone"), ("head", "head on frozen backbones (F0 / F1 / F2)"), ("early", "fine-tuned LM with audio input (F3s / F3c)")):
        ax.plot([], [], "s", color=FAMILY_COLOR[fam], label=lab, markersize=10)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.0))
    ax.set_title(f"Best system per cell, HEA at ERC~{t}, 984 test dialogues (depth-sweep configurations included where run)", fontsize=10)
    save(fig, f"{OUT_DIR}/summary_best_system.png")

    # (3) gain over the best single stream: rung x cell heat map
    rungs = ["F0", "F1", "F2", "F3s", "F3c"]
    extra = sorted({k for s in cells.values() for k in s if re.match(r"F3s_L\d+_A\d+$", k)}, key=lambda k: (int(re.findall(r"A(\d+)", k)[0]), int(re.findall(r"L(\d+)", k)[0])))
    rows = rungs + extra
    M = np.full((len(rows), len(order)), np.nan)
    for j, c in enumerate(order):
        s = cells[c]
        single = max(v["hea"] for k, v in ((k, ok(s, k)) for k in ("audio", "tlm")) if v)
        for i, r in enumerate(rows):
            v = ok(s, r)
            if v:
                M[i, j] = v["hea"] - single
    fig, ax = new_figure(figsize=(11, 0.45 * len(rows) + 1.8))
    lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1
    im = ax.imshow(M, cmap="RdBu", norm=mcolors.TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, "n/a" if np.isnan(M[i, j]) else f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                    color=("black" if np.isnan(M[i, j]) or abs(M[i, j]) < 0.6 * lim else "white"))
    ax.set_xticks(range(len(order)), names, fontsize=8); ax.set_yticks(range(len(rows)), [depth_label(r) for r in rows], fontsize=8)
    ax.set_title(f"Gain over the best single stream, HEA at ERC~{t} (n/a = the system cannot reach that ERC budget)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="HEA points")
    save(fig, f"{OUT_DIR}/summary_gain_heatmap.png")

    # (4) heads fitted on the train split (in-sample) vs the dev split (clean)
    fig, ax = new_figure(figsize=(11, 4))
    width = 0.26
    for k, (rung, color) in enumerate((("F0", "#1f77b4"), ("F1", "#ff7f0e"), ("F2", "#2ca02c"))):
        xs = np.arange(len(order)) + (k - 1) * width
        tr = [rung_stats(cells[c], rung, t, resolve=False)["hea"] if rung in cells[c] and ok(cells[c], rung) else np.nan for c in order]
        dv = [rung_stats(cells[c], rung + "_devfit", t, resolve=False)["hea"] if rung + "_devfit" in cells[c] and ok(cells[c], rung + "_devfit") else np.nan for c in order]
        ax.scatter(xs, tr, marker="o", facecolors="none", edgecolors=color, s=60, linewidths=1.5, label=f"{rung}, fitted on the train split (in-sample)")
        ax.scatter(xs, dv, marker="o", color=color, s=60, label=f"{rung}, fitted on the dev split (clean)")
        for x, a, b in zip(xs, tr, dv):
            if np.isfinite(a) and np.isfinite(b):
                ax.plot([x, x], [a, b], color=color, lw=2, alpha=0.6)
    single = [max(v["hea"] for k, v in ((k, ok(cells[c], k)) for k in ("audio", "tlm")) if v) for c in order]
    ax.plot(np.arange(len(order)), single, "k_", markersize=22, mew=1.5, label="best single stream")
    ax.set_xticks(range(len(order)), names, fontsize=8); ax.set_ylabel(f"HEA at ERC~{t} (%)"); style_axes(ax)
    ax.set_title("What fitting the heads on held-out dialogues changed (open = train-split fit, filled = dev-split fit)", fontsize=10)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12)); save(fig, f"{OUT_DIR}/summary_fit_split.png")

    # (5) the backbones on their own training dialogues vs dev vs test
    p = f"{OUT_DIR}/backbone_train_vs_test.json"
    if os.path.exists(p):
        ins = json.load(open(p))
        hs = sorted({int(k.split("_")[0][1:]) for k in ins})
        fig, axes = new_figure(1, 2, figsize=(10, 3.8), sharey=False)
        for ax, stream, color in zip(axes, ("audio", "tlm"), ("#6e6e6e", "#1f77b4")):
            for k, (split, alpha, hatch) in enumerate((("train", 1.0, ""), ("dev", 0.6, "//"), ("test", 0.3, ""))):
                ys = [ins.get(f"h{h}_{stream}_{split}", {}).get(str(t), {}).get("HEA", np.nan) for h in hs]
                ax.bar(np.arange(len(hs)) + (k - 1) * 0.27, ys, 0.27, color=color, alpha=alpha, hatch=hatch, label=f"on {split} dialogues")
            ax.set_xticks(range(len(hs)), [f"{h} ms" for h in hs]); ax.set_title(("audio model" if stream == "audio" else "T-LM") + f": HEA at ERC~{t}")
            ax.legend(frameon=False, fontsize=8); style_axes(ax)
        fig.suptitle("Each backbone scores higher on the dialogues it was trained on (train) than on dev or test", fontsize=10)
        save(fig, f"{OUT_DIR}/summary_insample.png")
    # (6) every system across horizons, one panel per delay; (7) F3 minus the frozen heads
    hs = sorted({h for h, _ in cells}); ds = sorted({d for _, d in cells})
    systems = [("audio", "audio only", "#6e6e6e", "-", "s"), ("tlm", "T-LM only", "#6e6e6e", "--", "s"),
               ("F0", "F0 logit head", "#1f77b4", "-", "o"), ("F1", "F1 state MLP", "#ff7f0e", "-", "o"), ("F2", "F2 window transformer", "#2ca02c", "-", "o"),
               ("F3s", "F3s (audio state, default join at input)", "#d62728", "-", "^"), ("F3c", "F3c (codec vectors)", "#9467bd", "-", "^"),
               ("F3s_best", "F3s, best join depth (where swept)", "#d62728", ":", "*")]

    def best_depth(s):
        keys = [k for k in s if re.match(r"F3s_L\d+_A\d+$", k)] + (["F3s"] if "F3s" in s else [])
        vals = [(ok(s, k)["hea"], k) for k in keys if ok(s, k)]
        return max(vals) if vals else None

    def value(s, key):
        if key == "F3s_best":
            b = best_depth(s); return b[0] if b else np.nan
        v = ok(s, key); return v["hea"] if v else np.nan

    fig, axes = new_figure(1, len(ds), figsize=(5.6 * len(ds), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, ds):
        for key, lab, color, ls, mk in systems:
            ys = [value(cells[(h, d)], key) if (h, d) in cells else np.nan for h in hs]
            if key == "F3s_best":   # only where the sweep exists (differs from the default)
                ys = [y if (h, d) in cells and best_depth(cells[(h, d)]) and best_depth(cells[(h, d)])[1] != "F3s" else np.nan for y, h in zip(ys, hs)]
            ax.plot(hs, ys, ls=ls, marker=mk, color=color, label=lab, markersize=(10 if mk == "*" else 6), lw=(1.2 if key in ("audio", "tlm") else 1.6))
        ax.set_xscale("log"); ax.set_xticks(hs, [str(h) for h in hs]); ax.minorticks_off(); ax.set_xlabel("horizon (ms)")
        ax.set_title(f"ASR delay {d} ms"); style_axes(ax)
    axes[0].set_ylabel(f"HEA at ERC~{t} (%)"); axes[-1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle(f"Every system across horizons (HEA at ERC~{t}; heads fitted on the dev split; F3 rows single seed except 480 ms / 0 ms)", fontsize=10)
    save(fig, f"{OUT_DIR}/summary_systems_by_horizon.png")

    fig, axes = new_figure(1, len(ds), figsize=(5.6 * len(ds), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    pairs = [("F3s", "F0", "#d62728", "F3s (default) − F0"), ("F3s", "F1", "#f28e8e", "F3s (default) − F1"),
             ("F3c", "F0", "#9467bd", "F3c − F0"), ("F3c", "F1", "#c5b0d5", "F3c − F1"),
             ("F3s_best", "F1", "#8c1515", "F3s best depth − F1 (where swept)")]
    w = 0.8 / len(pairs)
    for ax, d in zip(axes, ds):
        for i, (a, b, color, lab) in enumerate(pairs):
            diffs = []
            for h in hs:
                s = cells.get((h, d))
                va = value(s, a) if s else np.nan
                if a == "F3s_best" and s and (not best_depth(s) or best_depth(s)[1] == "F3s"):
                    va = np.nan
                vb = value(s, b) if s else np.nan
                diffs.append(va - vb)
            ax.bar(np.arange(len(hs)) + (i - (len(pairs) - 1) / 2) * w, diffs, w, color=color, label=lab)
            for x, y in zip(np.arange(len(hs)) + (i - (len(pairs) - 1) / 2) * w, diffs):
                if np.isfinite(y):
                    ax.text(x, y + (0.15 if y >= 0 else -0.15), f"{y:+.1f}", ha="center", va=("bottom" if y >= 0 else "top"), fontsize=6.5)
        ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(hs)), [f"{h} ms" for h in hs]); ax.set_title(f"ASR delay {d} ms"); style_axes(ax)
    axes[0].set_ylabel(f"HEA difference at ERC~{t} (points)"); axes[-1].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.suptitle("Early fusion (fine-tuned LM) minus the frozen heads: above zero = F3 is better (CIs are about ±1 point)", fontsize=10)
    save(fig, f"{OUT_DIR}/summary_f3_vs_heads.png")

    # the best-system table as text, for the notes
    L = [f"# Best system per cell, HEA at ERC~{t} (depth-sweep configurations included where they exist)", f"{'cell':12s} {'best system':48s} {'HEA':>5} {'vs best stream':>14}   runner-up"]
    for c, k1, h1, k2, h2, single in best_rows:
        L.append(f"{cell_name(*c):12s} {depth_label(k1):48s} {h1:5.1f} {h1 - single:+14.1f}   {depth_label(k2)} {h2:.1f}")
    open(f"{OUT_DIR}/summary_best_system.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print("summary figures ->", OUT_DIR)


def headline_key(s, kind, h):
    """The long-recipe early-fusion run at the horizon's depth winner: F3s with the middle audio block (A3) at ADAPTER_BLOCK[h]; F3c at
    the same block (its L0 run is the main F3c row, key F3c_e<E>).  None when the cell has no such run."""
    L, E = ADAPTER_BLOCK.get(h, 6), F3_LONG["epochs"]
    cands = [f"F3s_L{L}_A3_e{E}"] if kind == "F3s" else [f"F3c_L{L}_e{E}", f"F3c_e{E}"]
    return next((k for k in cands if k in s), None)


def headline():
    """OUT_DIR/summary_headline_by_horizon.{png,txt}: HEA by horizon at FIGURE_ERC for HEADLINE_SYSTEMS, one panel per ASR delay -- the
    figure of the 6 Dec 2026 progress report.  Unlike summary_systems_by_horizon.png, the early-fusion lines are the long-recipe runs at the
    horizon's depth winner (headline_key), never the superseded 3-epoch rows; the txt lists the plotted values (and ERC 10 / 25) with the keys."""
    import numpy as np
    from src.common.plotting import new_figure, save, style_axes
    cells = load_cells()
    if not cells:
        print("headline: no cells"); return
    t = FIGURE_ERC
    hs = sorted({h for h, _ in cells}); ds = sorted({d for _, d in cells})

    def value(s, key, h, tt):
        k = headline_key(s, key[:3], h) if key.endswith("_best") else key
        v = rung_stats(s, k, tt, resolve=not key.endswith("_best")) if k else None
        return (v["hea"], k) if v and abs(v["erc"] - tt) <= 2 else (np.nan, k)

    lines = ["# HEA at matched ERC by horizon for the report's systems (HEADLINE_SYSTEMS); early fusion = the long-recipe run at the horizon's",
             f"# depth winner (headline_key / ADAPTER_BLOCK), mean over seeds.  {len(cells)} cells, 984 test dialogues; n/a = budget not reachable or no run.",
             "system    | delay |  ERC | " + " | ".join(f"h{h:<4d}" for h in hs) + " | keys"]
    fig, axes = new_figure(1, len(ds), figsize=(5.2 * len(ds), 3.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, ds):
        for key, lab, color, ls, mk in HEADLINE_SYSTEMS:
            vals = [value(cells[(h, d)], key, h, t) if (h, d) in cells else (np.nan, None) for h in hs]
            ax.plot(hs, [v for v, _ in vals], ls=ls, marker=mk, color=color, label=lab, lw=(1.2 if key in ("audio", "tlm") else 1.8), markersize=6)
            for tt in sorted({t, 10, 15, 25}):
                vv = [value(cells[(h, d)], key, h, tt) if (h, d) in cells else (np.nan, None) for h in hs]
                lines.append(f"{key:9s} | {d:5d} | {tt:4d} | " + " | ".join("  n/a" if np.isnan(v) else f"{v:5.1f}" for v, _ in vv) + " | " + ", ".join(str(k) for _, k in vv))
        ax.set_xscale("log"); ax.set_xticks(hs, [str(h) for h in hs]); ax.minorticks_off(); ax.set_xlabel("horizon (ms)")
        ax.set_title(f"ASR delay {d} ms"); style_axes(ax)
    axes[0].set_ylabel(f"HEA at ERC~{t} (%)"); axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"Accuracy by horizon at equal cost (ERC~{t}): early fusion at its best depth, mean of 3 seeds", fontsize=10)
    save(fig, f"{OUT_DIR}/summary_headline_by_horizon.png")
    open(f"{OUT_DIR}/summary_headline_by_horizon.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("headline ->", OUT_DIR)


# ----------------------------------------------------------------------------- figures (CPU)
def figures():
    import numpy as np
    from src.common.plotting import new_figure, save, style_axes
    cells = load_cells()
    if not cells:
        print("figures: no cell summaries")
        return
    t = FIGURE_ERC
    delays = sorted({d for _, d in cells})
    horizons = sorted({h for h, _ in cells})
    names = [r for r, _ in ROWS]
    # (i) ladder by horizon
    fig, axes = new_figure(1, len(delays), figsize=(5.2 * len(delays), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, d in zip(axes, delays):
        for h in horizons:
            s = cells.get((h, d))
            if not s:
                continue
            st = [rung_stats(s, r, t) for r in names]
            st = [v if v and abs(v["erc"] - t) <= 2 else None for v in st]   # unreachable budget -> no point
            y = [v["hea"] if v else np.nan for v in st]
            err = [[max(0.0, v["hea"] - v["lo"]) if v else 0 for v in st], [max(0.0, v["hi"] - v["hea"]) if v else 0 for v in st]]
            ax.errorbar(range(len(names)), y, yerr=err, marker="o", capsize=3, label=f"h = {h} ms")
        ax.set_xticks(range(len(names)), ["audio", "T-LM", "F0", "F1", "F2", "F3s", "F3c"])
        ax.set_title(f"ASR delay {d} ms"); ax.set_ylabel(f"HEA at ERC~{t} (%)"); style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Fusion depth ladder: F0-F2 on frozen backbones, F3s / F3c fine-tune the T-LM (bars: 95 % CI over dialogues, seed 0)", fontsize=10)
    save(fig, f"{OUT_DIR}/ladder_by_horizon.png")
    # (ii) gains per rung step vs delay
    fig, axes = new_figure(1, 2, figsize=(10, 4), sharey=True)
    for ax, (a, b, title) in zip(axes, (("F0", "F1", "F1 - F0"), ("F1", "F2", "F2 - F1"))):
        w = 0.8 / max(len(delays), 1)
        for i, d in enumerate(delays):
            def hea_ok(cell, r):
                v = rung_stats(cell, r, t)
                return v["hea"] if v and abs(v["erc"] - t) <= 2 else np.nan
            g = [(hea_ok(cells[(h, d)], b) - hea_ok(cells[(h, d)], a)) if (h, d) in cells else np.nan for h in horizons]
            ax.bar(np.arange(len(horizons)) + i * w, g, w, label=f"d = {d} ms")
        ax.axhline(0, color="k", lw=0.6); ax.set_xticks(np.arange(len(horizons)) + w * (len(delays) - 1) / 2, [str(h) for h in horizons])
        ax.set_xlabel("horizon (ms)"); ax.set_title(f"{title}, HEA at ERC~{t}"); style_axes(ax)
    axes[0].set_ylabel("HEA points"); axes[0].legend(frameon=False, fontsize=8)
    save(fig, f"{OUT_DIR}/delay_gain.png")
    # (iii) gain over the best single stream vs parameters
    fig, ax = new_figure(figsize=(5.5, 4))
    for (h, d), s in sorted(cells.items()):
        ok = lambda r: (lambda v: v if v and abs(v["erc"] - t) <= 2 else None)(rung_stats(s, r, t))
        if not (ok("audio") and ok("tlm")):
            continue
        single = max(ok("audio")["hea"], ok("tlm")["hea"])
        pts = [(ok(r)["params"], ok(r)["hea"] - single) for r in ("F0", "F1", "F2", "F3s", "F3c") if ok(r)]
        ax.plot([max(p, 1) for p, _ in pts], [g for _, g in pts], marker="o", label=f"h {h} d {d}")
    ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("trainable parameters of the fusion head"); ax.set_ylabel(f"HEA gain over the best single stream (ERC~{t})")
    ax.legend(frameon=False, fontsize=7, ncol=2); style_axes(ax)
    save(fig, f"{OUT_DIR}/cost.png")
    # (iv) depth sweep: HEA vs injection block L, one line per audio block A
    import re
    depth_cells = [(h, d) for (h, d) in DEPTH_CELLS if (h, d) in cells and any(re.match(r"F3s_L\d+_A\d+$", k) for k in cells[(h, d)])]
    if depth_cells:
        fig, axes = new_figure(1, len(depth_cells), figsize=(5 * len(depth_cells), 4), sharey=False)
        axes = np.atleast_1d(axes)
        for ax, (h, d) in zip(axes, depth_cells):
            s = cells[(h, d)]
            for A in sorted({int(m[2]) for k in s for m in [re.match(r"F3s_L(\d+)_A(\d+)$", k)] if m} | ({6} if "F3s" in s else set())):
                pts = []
                for L in sorted(DEPTH_BLOCKS):
                    key = "F3s" if (L, A) == (INJECT_BLOCK, 6) else f"F3s_L{L}_A{A}"
                    v = rung_stats(s, key, t) if key in s else None
                    if v and abs(v["erc"] - t) <= 2:
                        pts.append((L, v["hea"], max(0.0, v["hea"] - v["lo"]), max(0.0, v["hi"] - v["hea"])))
                if pts:
                    ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[[p[2] for p in pts], [p[3] for p in pts]], marker="o", capsize=3, label=f"audio block A = {A}")
            for r, ls in (("tlm", ":"), ("F1", "--")):
                v = rung_stats(s, r, t)
                if v and abs(v["erc"] - t) <= 2:
                    ax.axhline(v["hea"], ls=ls, color="k", lw=0.8, label=("T-LM only" if r == "tlm" else "F1 (frozen)"))
            ax.set_xticks(sorted(DEPTH_BLOCKS)); ax.set_xlabel("injection block L (0 = input, 12 = after last block)")
            ax.set_ylabel(f"HEA at ERC~{t} (%)"); ax.set_title(f"h = {h} ms, ASR delay {d} ms"); ax.legend(frameon=False, fontsize=8); style_axes(ax)
        save(fig, f"{OUT_DIR}/depth.png")
    print("figures ->", OUT_DIR)


def main():
    stages, _ = settings(globals(), __doc__, presets={"ROUND": {"r2": ROUND2}, "SMOKE": {True: SMOKE_SETTINGS}})
    if stage("splits", stages):
        splits()
    if stage("export_audio", stages):
        export_audio()
    if stage("export_text", stages):
        export_text()
    if stage("heads", stages):
        heads()
    if stage("early", stages):
        early()
    if stage("depth", stages):
        depth()
    if stage("early_curve", stages):
        early_curve()
    if stage("epochs", stages):
        epochs()
    if stage("controls", stages):
        controls()
    if stage("insample", stages):
        insample()
    if stage("export_fold", stages):
        export_fold()
    if stage("state_source", stages):
        state_source()
    if stage("tlm_init", stages):
        tlm_init()
    if stage("lpft", stages):
        lpft()
    if stage("adapter", stages):
        adapter()
    if stage("records", stages):
        records()
    if stage("tables", stages):
        tables()
        best_by_horizon()
        best_by_horizon(BEST_TABLE_SYSTEMS_ALL, "best_by_horizon_all")
        comparison_table()
        if STATE_SOURCE_CELLS:
            state_source_table()
        if TLM_INIT_CELLS:
            tlm_init_table()
        if ADAPTER_CELLS:
            adapter_table()
        backbone_curve()
        epoch_check()
    if stage("figures", stages):
        figures()
        learning_curve()
        training_curves()
        focus_curves()
        learning_curve_slopes()
        f0_vs_f1()
        epoch_curves()
        loss_curves()
    if stage("summary", stages):
        summary()
    if stage("headline", stages):
        headline()


if __name__ == "__main__":
    main()
