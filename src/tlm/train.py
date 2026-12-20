"""Fine-tune the timing-aware text model (T-LM) at ONE constant ASR delay, or on a measured word stream (--stream: a real
recogniser's words at their real arrival frames, exp8).  See timing_lm_plan.md.

Smoke (local, <= a few hundred turns):
    python -m src.tlm.train --out output/tlm_smoke --delay_ms 0 --vad_json <train vad json> \
        --max_train_turns 200 --max_val_turns 200 --epochs 1 --bs 8
Full (cluster):
    python -m src.tlm.train --out output/tlm_d240 --delay_ms 240 --vad_json data/vad/train_dev_user_turns.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.tlm.data import (build_examples, FREQ, get_tokenizer, label_stats, load_json, make_collate, read_id_list, render, split_train_val, subsample, TimingDataset, vad_from_processed)
from src.tlm.model import TimingLM, masked_bce, pick_device, save_checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_json", default=os.path.join(ROOT, "data/SpokenWOZ/text_5700_train_dev/data.json"))
    ap.add_argument("--val_list", default=os.path.join(ROOT, "data/SpokenWOZ/text_5700_train_dev/valListFile.json"))
    ap.add_argument("--vad_json", required=True, help="src.tlm.vad_turns output for train_dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--delay_ms", type=int, default=None, help="constant ASR delay of every turn (required unless --delay_mix)")
    ap.add_argument("--delay_mix", default=None, help="mixed-delay model: comma-separated delays (ms); every training / validation "
                    "turn gets one of them, drawn uniformly, so the model never knows the latency; overrides --delay_ms")
    ap.add_argument("--stream", default=None, help="train on a MEASURED word stream of the train/dev dialogues (json of exp8 stage streams: a real "
                    "recogniser's words at their arrival frames) instead of the dataset words at a constant delay; the turns, their frames and their "
                    "labels stay the dataset's, and only the dialogues the stream holds are used")
    ap.add_argument("--stream_clock", default="own", choices=["own", "delay"],
                    help="staleness clock of a --stream word: its own time (the recogniser's word start; --delay_ms is then unused), or (arrival - delay_ms)")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--horizon_ms", type=int, default=960)
    ap.add_argument("--context_turns", type=int, default=6)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--min_turn_s", type=float, default=2.0, help="drop training turns with acoustic duration below this")
    ap.add_argument("--no_words", action="store_true", help="ablation: drop all current-turn words (ticks only); with --context_turns 0 = learned timer")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--eval_bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--lr_schedule", default="linear", choices=["linear", "constant"],
                    help="after the warm-up: linear decay to zero at the last planned step (the 3-epoch recipe), or constant (exp7 epoch check: up to 10 epochs with early stopping, so the end of training is not planned)")
    ap.add_argument("--pos_weight", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--max_train_turns", type=int, default=None)
    ap.add_argument("--max_val_turns", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="auto", choices=["auto", "bf16", "fp16", "off"])
    ap.add_argument("--seed", type=int, default=0)
    # early fusion (exp7 F3s / F3c) and the controls
    ap.add_argument("--audio", default="none", choices=["none", "state", "mimi"],
                    help="per-token audio vector added to the residual stream: the frozen audio model's state or the Mimi codec vectors at the token's delivery frame")
    ap.add_argument("--audio_dirs", nargs="*", default=[], help="state: dirs of <dialogue>.pt with 'latent'; mimi: cached-codes dirs")
    ap.add_argument("--inject_block", type=int, default=0, help="GPT-2 block whose output receives the audio (0 = the input embeddings)")
    ap.add_argument("--init", default=None, help="start from a trained T-LM checkpoint folder (src.tlm.model.save_checkpoint: model.pt): every "
                    "weight but the audio projection, which stays zero, so step 0 IS that model; a dev check at step 0 makes it a checkpoint "
                    "candidate (exp7 tlm_init: F3 warm-started from the cell's T-LM instead of plain GPT-2)")
    # exp7 `lpft` (20 Nov 2026): the probe-then-fine-tune warm start (Kumar et al. 2022) -- for the first --probe_steps steps only the audio
    # projection trains (every loaded weight frozen, rate --probe_lr with a 10 % warm-up), then everything trains at its group rate after a
    # fresh warm-up of --warmup_steps steps; the patience counter restarts at the probe's end (a dev check is made there)
    ap.add_argument("--probe_steps", type=int, default=0, help="steps of the projection-only probe before the full fine-tune (0 = none)")
    ap.add_argument("--probe_lr", type=float, default=1e-4, help="learning rate of the projection during the probe")
    ap.add_argument("--warmup_steps", type=int, default=0, help="warm-up length in steps (0 = the --warmup fraction of the planned steps); "
                    "with a probe: the warm-up after it")
    # exp7 `adapter` (20 Nov 2026): the frozen T-LM with an audio adapter -- only the audio projection (and the LoRA adapters) train
    ap.add_argument("--freeze_backbone", action="store_true", help="train only the audio projection and the LoRA adapters: the loaded weights, "
                    "head and timing embeddings stay as they are (use with --init)")
    ap.add_argument("--lora_rank", type=int, default=0, help="rank of the LoRA correction on the GPT-2 blocks of --lora_blocks (0 = none)")
    ap.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA scale alpha (the correction is scaled by alpha / rank)")
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_blocks", default="after", help="'after' = the blocks that process the injected audio (--inject_block .. 11, 0-based), "
                    "'all', or a comma-separated list of 0-based block indices")
    ap.add_argument("--no_staleness", action="store_true", help="ablation: every staleness bucket = NA (ticks keep the time, the clock is gone)")
    ap.add_argument("--dialogue_ids", default=None, help="restrict train / val to these dialogue ids (smoke runs with a few audio files)")
    ap.add_argument("--select", default="auc", choices=["auc", "hea"],
                    help="checkpoint selection / early stopping on the dev split: frame AUC, or the mean HEA at matched ERC 25 / 15 / 10 "
                         "through the metric sweep (the reported metric; needs --processed for the dev dialogues' frame grid)")
    ap.add_argument("--processed", default=os.path.join(ROOT, "data/dump_traindev_meta/processed_test.json"),
                    help="--select hea: the audio pipeline's processed json of the train/dev split (turn bounds on the frame grid)")
    return ap.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, pos_weight):
    from sklearn.metrics import average_precision_score, roc_auc_score
    model.eval(); probs, ys, losses = [], [], []
    for b in loader:
        ids = b["input_ids"].to(device); st = b["stale"].to(device); am = b["attention_mask"].to(device)
        mask = b["label_mask"].to(device); y = b["labels"].to(device)
        logits = model(ids, st, am, audio=b["audio"].to(device) if "audio" in b else None)
        losses.append(masked_bce(logits.float(), y, mask, pos_weight).item())
        probs.append(torch.sigmoid(logits[mask]).float().cpu().numpy()); ys.append(y[mask].cpu().numpy())
    p = np.concatenate(probs); y = np.concatenate(ys); pred = (p >= 0.5).astype(int)
    model.train()
    return {"loss": float(np.mean(losses)), "n_tokens": int(len(y)), "pos_frac": float(y.mean()),
            "auc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "ap": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "acc@0.5": float((pred == y).mean())}


def main():
    args = parse()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")

    def log(d):
        d["time"] = time.strftime("%H:%M:%S"); print(json.dumps(d), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(d) + "\n")

    device = pick_device(args.device)
    amp = args.amp
    if amp == "auto":
        amp = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else ("fp16" if device.type == "cuda" else "off")
    log({"event": "start", "args": vars(args), "device": str(device), "amp": amp})

    train_dev = load_json(args.train_json); val_ids = read_id_list(args.val_list)
    vad = json.load(open(args.vad_json))
    tr_dlg, va_dlg = split_train_val(train_dev, val_ids)
    if args.dialogue_ids:
        keep = set(read_id_list(args.dialogue_ids))
        tr_dlg = {k: v for k, v in tr_dlg.items() if k in keep}; va_dlg = {k: v for k, v in va_dlg.items() if k in keep}
    stream = json.load(open(args.stream)) if args.stream else None
    n_no_stream = 0
    if stream is not None:   # a dialogue the recogniser did not hear would train as "no word ever arrives": leave it out, and say so
        n_no_stream = sum(k not in stream["streams"] for d in (tr_dlg, va_dlg) for k in d)
        tr_dlg = {k: v for k, v in tr_dlg.items() if k in stream["streams"]}; va_dlg = {k: v for k, v in va_dlg.items() if k in stream["streams"]}
        assert tr_dlg and va_dlg, f"--stream {args.stream} holds {len(tr_dlg)} training and {len(va_dlg)} validation dialogues"
    h_frames = args.horizon_ms // 80                    # label window: the last h_frames frames of every training turn
    mix = [int(x) for x in args.delay_mix.split(",")] if args.delay_mix else None
    if mix is None and args.delay_ms is None:
        sys.exit("give --delay_ms (constant delay) or --delay_mix (one delay per turn from a list)")
    d0 = 0 if mix else args.delay_ms
    tr_ex = build_examples(tr_dlg, vad, d0, args.context_turns, min_turn_s=args.min_turn_s, no_words=args.no_words, h_frames=h_frames,
                           delay_choices=mix, seed=args.seed, stream=stream, stream_clock=args.stream_clock)
    va_ex = build_examples(va_dlg, vad, d0, args.context_turns, min_turn_s=args.min_turn_s, no_words=args.no_words, h_frames=h_frames,
                           delay_choices=mix, seed=args.seed + 1, stream=stream, stream_clock=args.stream_clock)
    tr_ex = subsample(tr_ex, args.max_train_turns, args.seed); va_ex = subsample(va_ex, args.max_val_turns, args.seed)
    delays = {}
    for ex in tr_ex:
        delays[ex.delay_ms] = delays.get(ex.delay_ms, 0) + 1
    log({"event": "data", "train": label_stats(tr_ex), "val": label_stats(va_ex),
         "train_dialogues": len(tr_dlg), "val_dialogues": len(va_dlg),
         "train_turns_per_delay_ms": {str(k): v for k, v in sorted(delays.items())},   # the knob, visible in the data
         **({"stream": {"file": args.stream, "name": stream.get("name"), "clock": args.stream_clock, "dialogues_without_stream_left_out": n_no_stream,
                        "train_words": sum(e.n_words_total for e in tr_ex), "train_words_delivered_in_turn": sum(e.n_words_seen for e in tr_ex),
                        "train_turns_without_a_word": sum(e.n_words_total == 0 for e in tr_ex)}} if stream is not None else {})})
    for ex in tr_ex[:3]:
        print("  " + render(ex, 30))

    tok = get_tokenizer(args.model)
    from src.tlm.audio_input import make_source
    audio = make_source(args.audio, args.audio_dirs, device="cpu")
    if audio is not None:
        audio.preload(sorted({ex.dialogue for ex in tr_ex + va_ex}), log=lambda s: log({"event": "audio", "kind": args.audio, "inject_block": args.inject_block, "msg": s}))
    t0 = time.time()
    tr_ds = TimingDataset(tr_ex, tok, args.max_len, audio=audio, no_staleness=args.no_staleness)
    va_ds = TimingDataset(va_ex, tok, args.max_len, audio=audio, no_staleness=args.no_staleness)
    sel = None   # --select hea: the dev dialogues as the metric sees them (every turn, frame grid of the audio pipeline)
    if args.select == "hea":
        from src.tlm.evaluate import aligned_all, run_model
        from src.common.metrics import matched_rows, sweep
        processed = json.load(open(args.processed))
        keys = sorted(k for k in va_dlg if k in processed)
        vad_sel, _ = vad_from_processed(processed, va_dlg, keys)
        keys = [k for k in keys if k in vad_sel]
        ex_sel = build_examples(va_dlg, vad_sel, d0, args.context_turns, min_turn_s=None, ids=keys, no_words=args.no_words, h_frames=h_frames,
                                delay_choices=mix, seed=args.seed + 1, stream=stream, stream_clock=args.stream_clock)
        ds_sel = TimingDataset(ex_sel, tok, args.max_len, audio=audio, no_staleness=args.no_staleness)
        aligned_sel, lengths_sel = aligned_all(processed, keys)
        sel = dict(ds=ds_sel, dl=None, aligned=aligned_sel, lengths=lengths_sel, targets=(25, 15, 10))
        log({"event": "select", "criterion": "hea", "dialogues": len(keys), "turns": len(ex_sel)})
    lens = [len(x["input_ids"]) for x in tr_ds.items]
    log({"event": "tokenised", "sec": round(time.time() - t0, 1), "mean_len": float(np.mean(lens)),
         "p90_len": float(np.percentile(lens, 90)), "max_len": int(max(lens))})
    collate = make_collate(tok.pad_token_id)
    tr_dl = DataLoader(tr_ds, batch_size=args.bs, shuffle=True, collate_fn=collate, num_workers=args.num_workers)
    va_dl = DataLoader(va_ds, batch_size=args.eval_bs, shuffle=False, collate_fn=collate, num_workers=args.num_workers)
    if sel:
        sel["dl"] = DataLoader(sel["ds"], batch_size=args.eval_bs, shuffle=False, collate_fn=collate, num_workers=args.num_workers)

    def dev_hea(model):
        """Mean HEA at the matched ERC targets on the dev split (the reported metric), through the same sweep as the tables."""
        model.eval()
        fp, _, _ = run_model(model, sel["ds"], sel["dl"], sel["lengths"], device)
        model.train()
        _, _, rows = sweep(fp, sel["aligned"], args.horizon_ms, FREQ)
        m = matched_rows(rows, sel["targets"])
        return float(np.mean([m[t]["HEA"] for t in sel["targets"]])), {str(t): m[t]["HEA"] for t in sel["targets"]}

    lora_blocks = ()
    if args.lora_rank > 0:
        from transformers import AutoConfig
        n_blocks = AutoConfig.from_pretrained(args.model).n_layer
        if args.lora_blocks == "after":
            lora_blocks = tuple(range(args.inject_block, n_blocks))   # block L (1-based) is hooked at index L-1: the audio is read from index L on
        elif args.lora_blocks == "all":
            lora_blocks = tuple(range(n_blocks))
        else:
            lora_blocks = tuple(int(x) for x in args.lora_blocks.split(","))
    model = TimingLM(args.model, vocab_size=len(tok), dropout=args.dropout, audio_dim=audio.dim if audio else None,
                     inject_block=args.inject_block, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                     lora_blocks=lora_blocks).to(device)
    if args.init:   # the trained T-LM's weights (a packed half-precision model.pt is cast back by copy_); only audio_proj.* / lora.* may be missing
        res = model.load_state_dict(torch.load(os.path.join(args.init, "model.pt"), map_location="cpu"), strict=False)
        assert not res.unexpected_keys and all(k.startswith(("audio_proj.", "lora.")) for k in res.missing_keys), (res.missing_keys, res.unexpected_keys)
        log({"event": "init", "from": args.init, "missing": [k for k in res.missing_keys if not k.startswith("lora.")] + (["lora.*"] if any(k.startswith("lora.") for k in res.missing_keys) else [])})
    new_params = (list(model.audio_proj.parameters()) if audio else []) + (list(model.lora.parameters()) if args.lora_rank > 0 else [])
    if args.freeze_backbone:   # the adapter setting: only the new modules train
        new_ids = {id(p) for p in new_params}
        for p in model.parameters():
            p.requires_grad_(id(p) in new_ids)
    trainable = [p for p in model.parameters() if p.requires_grad]   # what trains after the probe (everything, or the new modules)
    head_params = [p for p in list(model.head.parameters()) + list(model.time_emb.parameters()) + new_params if p.requires_grad]
    head_ids = {id(p) for p in head_params}
    body_params = [p for p in trainable if id(p) not in head_ids]
    groups = [g for g in ({"params": body_params, "lr": args.lr}, {"params": head_params, "lr": args.head_lr}) if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    steps_per_epoch = len(tr_dl); total = steps_per_epoch * args.epochs
    warm = args.warmup_steps or int(args.warmup * total)
    probe = args.probe_steps
    assert probe == 0 or (audio is not None and args.init), "--probe_steps needs --audio and --init (the probe trains the projection of a loaded T-LM)"
    assert probe < total, f"--probe_steps {probe} must be shorter than the planned {total} steps"
    probe_warm = max(1, probe // 10)
    decay = (lambda s: max(0.0, (total - s) / max(1, total - warm))) if args.lr_schedule == "linear" else (lambda s: 1.0)

    def lr_factor(s):   # multiplies every group's base rate; during the probe only the projection (head group) has gradients
        if s < probe:
            return args.probe_lr / args.head_lr * min(1.0, (s + 1) / probe_warm)
        s -= probe
        return (s + 1) / max(1, warm) if s < warm else decay(s + probe)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    scaler = torch.amp.GradScaler("cuda") if amp == "fp16" else None
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)
                if amp != "off" else torch.autocast(device_type="cpu", enabled=False))
    eval_every = args.eval_every or steps_per_epoch
    log({"event": "model", "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
         "trainable_M": round(sum(p.numel() for p in trainable) / 1e6, 2), "lora_blocks": list(lora_blocks),
         "steps_per_epoch": steps_per_epoch, "total_steps": total, "probe_steps": probe, "warmup_steps": warm})
    if probe:   # the probe: every loaded weight frozen, the projection alone trains
        proj_ids = {id(p) for p in model.audio_proj.parameters()}
        for p in trainable:
            p.requires_grad_(id(p) in proj_ids)

    best_auc, bad, step = -1.0, 0, 0   # best_auc holds the best value of the selection criterion (AUC or dev HEA)
    model.train()
    ckpt_args = dict(vars(args)); ckpt_args["audio_dim"] = audio.dim if audio else None; ckpt_args["lora_blocks"] = list(lora_blocks)

    def dev_check(ep):
        """One dev evaluation at the current step: logs it, saves the checkpoint when the criterion improved; True = patience exhausted."""
        nonlocal best_auc, bad
        m = evaluate(model, va_dl, device, args.pos_weight); m.update({"event": "val", "epoch": ep, "step": step})
        if sel:
            m["hea"], m["hea_at"] = dev_hea(model)
        m["criterion"] = args.select; m["crit"] = m["hea"] if sel else m["auc"]
        log(m)
        if m["crit"] > best_auc:
            best_auc, bad = m["crit"], 0
            save_checkpoint(os.path.join(args.out, "best"), model, tok, ckpt_args)
            with open(os.path.join(args.out, "best_val.json"), "w") as f:
                json.dump(m, f, indent=2)
            log({"event": "saved_best", args.select: best_auc, "step": step})
            return False
        bad += 1
        return bad >= args.patience

    if args.init:   # step 0 = the initial model itself: a checkpoint candidate, so the fine-tune cannot select below its start
        dev_check(0)
    for ep in range(args.epochs):
        t_ep = time.time(); run_loss = 0.0; n_loss = 0
        for b in tr_dl:
            ids = b["input_ids"].to(device); st = b["stale"].to(device); am = b["attention_mask"].to(device)
            mask = b["label_mask"].to(device); y = b["labels"].to(device)
            with autocast:
                logits = model(ids, st, am, audio=b["audio"].to(device) if "audio" in b else None)
            loss = masked_bce(logits.float(), y, mask, args.pos_weight)
            opt.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip); scaler.step(opt); scaler.update()
            else:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip); opt.step()
            sched.step(); step += 1
            if device.type == "mps" and step % 20 == 0:
                torch.mps.empty_cache()
            run_loss += loss.item(); n_loss += 1
            if step % 50 == 0:
                log({"event": "train", "epoch": ep, "step": step, "loss": round(run_loss / n_loss, 4),
                     "lr": sched.get_last_lr()[0], "sec": round(time.time() - t_ep)})
                run_loss = 0.0; n_loss = 0
            if probe and step == probe:   # the probe ends: a dev check (its result is a candidate), then everything trains, patience restarts
                for p in trainable:
                    p.requires_grad_(True)
                dev_check(ep); bad = 0
                log({"event": "probe_end", "step": step, f"best_{args.select}": best_auc})
                continue
            if (step % eval_every == 0 or step == total) and dev_check(ep):
                log({"event": "early_stop", f"best_{args.select}": best_auc, "step": step}); return
        log({"event": "epoch_end", "epoch": ep, "sec": round(time.time() - t_ep)})
    log({"event": "done", f"best_{args.select}": best_auc})


if __name__ == "__main__":
    main()
