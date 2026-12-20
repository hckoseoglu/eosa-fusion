# `src/fusion/` — the late-fusion head

`head.py` fits a logistic regression over `[audio logit, T-LM logit, audio × T-LM]` per 80 ms frame (3 weights +
bias; both base models frozen) on the SpokenWOZ train split (dev split for validation), then sweeps fusion /
"audio only" / "T-LM only" on an eval set with the shared EPA metric sweep (`src/common/metrics.py`). The two
single-system rows re-scored from the same inputs must reproduce their own tables (a sanity check that runs every
time). Frame labels and turn masks come from `src/common/labels.py`.

It is driven by `src/experiments/exp5_fusion.py` (stage `heads`, one call per eval set × delay × horizon × metric
filter; the T-LM probabilities of a cell are those of the T-LM trained for that horizon and delay, exp2 stage
`traindev`) and can be called directly:

```
python -m src.fusion.head --delay_ms 240 --tlm_probs output/tlm/h960/d240/merged_frame_probs.pt \
    --audio_dirs output/audio_dump/full_slim output/audio_dump/traindev_slim \
    --train_ids results/fusion/train_ids.txt --val_ids results/fusion/dev_ids.txt \
    --test_ids results/selected_50_dialogues.txt --out output/fusion/pinned50/d240_h960_min1
```
