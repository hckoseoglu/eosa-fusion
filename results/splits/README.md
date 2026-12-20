# Dialogue sets of the clean fusion round (exp7 stage `splits`, seed 0)

Carved out of the SpokenWOZ train split (`results/fusion/train_ids.txt`, 4200 dialogues) with a seeded shuffle:

- `head_fit.txt`: 800 dialogues
- `head_stop.txt`: 200 dialogues
- `backbone_train.txt`: 3200 dialogues
- `fold_a.txt`: 1600 dialogues
- `fold_b.txt`: 1600 dialogues
- `backbone_train_plus_dev.txt`: 3700 dialogues
- `head_all.txt`: 1000 dialogues

Roles: `backbone_train` trains the audio model and the T-LMs (early stopping on the dev split `results/fusion/dev_ids.txt` as before;
`backbone_train_plus_dev` is the id list their training reads); `head_all` = head_fit + head_stop (the dialogues the backbones
are run over for the heads);
`fold_a` / `fold_b` train the two out-of-fold audio models whose states feed F3s on the other half; `head_fit` / `head_stop`
fit and stop the heads F0 / F1 / F2 (and the learning curve); the test set `results/selected_984_dialogues.txt` is untouched.
No dialogue is used by two roles.
