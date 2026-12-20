# F0 / F1 / F3s / F3c side by side: HEA at the matched ERC target (mean over 3 seeds; F0 has none), 95 % interval = test-set
# bootstrap over dialogues + seed spread combined.  **Bold** = best mean and every system whose interval overlaps it (a tie).
# '*' = budget not reachable, '-' = not trained in this cell.  The letter after a number is the TRAINING STATE of that system in that cell:
#   U = under-trained by the selection metric: the selected checkpoint (best dev HEA) is one of the last two dev checks
#       -> fix: more epochs (the long recipe: constant lr, early stopping, higher cap), then re-compare
#   O = over-fitting by the loss: the dev loss rose > 3 % above its minimum while training went on (the training loss kept falling)
#       -> the selected checkpoint (dev HEA) sits before or at the start of the rise; to gain more: stop earlier / lower lr / regularise
#          the audio projection / more data -- not more epochs
#   UO = both: dev HEA still improves at the cap while the dev loss already rises (the ranking improves, the calibration drifts)
#       -> a higher cap may add a little; regularisation or more data is the safer lever
#   S = seed-unstable: the three seeds' test HEA spread (sd) > 2 points -> fix: more seeds before any claim; for F3s also train and test
#       on states of the SAME audio model (now: fold models for training, bb3200 for test; the state spaces are not interchangeable)
#   C = converged: stopped by patience, best checkpoint before the last two checks, dev loss flat -> the remaining gap is data / model
# Codes combine (US = under-trained and unstable).  F0 is a logistic regression (no epochs): no code.
# Columns: F0 logit head = F0; F1 state MLP = F1; F3s L0/A3, 3 ep = F3s_L0_A3; F3s L6/A3, 3 ep = F3s_L6_A3; F3s L0/A3, long = F3s_L0_A3_e15; F3s L6/A3, long = F3s_L6_A3_e15; F3c L0, 3 ep = F3c_short; F3c L0, long = F3c_e15; F3c L6, long = F3c_L6_e15; F3s L6/A3, long, T-LM init = F3s_L6_A3_tlminit_e15; F3c L0, long, T-LM init = F3c_tlminit_e15; F3c L0, long, T-LM init + probe = F3c_lpft_e15; F3c adapter P, frozen T-LM = F3c_adP; F3c adapter PL, frozen T-LM = F3c_adPL.  L = GPT-2 block that receives the audio (0 = input),
# A = audio-model block the state comes from (6 = final), 3 ep = the 3-epoch linear-decay recipe, long = F3_LONG ({'epochs': 15, 'eval_every': 500, 'patience': 4, 'lr_schedule': 'constant'}).

## ASR delay 0 ms, HEA at ERC~25

| horizon | F0 logit head | F1 state MLP | F3s L0/A3, 3 ep | F3s L6/A3, 3 ep | F3s L0/A3, long | F3s L6/A3, long | F3c L0, 3 ep | F3c L0, long | F3c L6, long | F3s L6/A3, long, T-LM init | F3c L0, long, T-LM init | F3c L0, long, T-LM init + probe | F3c adapter P, frozen T-LM | F3c adapter PL, frozen T-LM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 240 ms | 77.9 [77.1, 78.7] | 83.4 [81.7, 85.1] C | **94.6 [92.9, 96.3]** C | 89.1 [87.0, 91.3] C | **95.4 [94.6, 96.2]** C | 91.3 [89.4, 93.2] C | 89.3 [85.0, 93.6] S | 92.3 [91.2, 93.3] C | 88.7 [87.3, 90.0] C | 87.1 [85.4, 88.7] O | 89.7 [86.9, 92.4] C | 87.6 [83.5, 91.8] C | 91.1 [90.1, 92.1] C | **88.9 [82.9, 95.0]** S |
| 320 ms | 75.6 [74.5, 76.7] | 77.9 [76.4, 79.5] C | **85.4 [83.3, 87.4]** C | 82.5 [80.9, 84.1] C | **87.5 [84.7, 90.3]** C | **83.2 [79.5, 86.9]** O | **82.1 [79.1, 85.0]** C | **84.9 [81.2, 88.6]** C | **83.2 [80.6, 85.7]** C | **83.1 [80.7, 85.6]** O | **85.7 [83.1, 88.2]** C | 81.1 [80.0, 82.1] C | **82.8 [79.2, 86.4]** C | 78.0 [75.6, 80.3] C |
| 480 ms | 68.8 [67.8, 69.8] | 70.0 [68.6, 71.4] C | 70.3 [69.3, 71.3] U | **72.9 [70.8, 75.0]** U | 72.1 [70.5, 73.6] O | **74.9 [73.0, 76.7]** O | 68.7 [66.7, 70.6] U | **73.9 [72.0, 75.7]** O | **75.4 [74.2, 76.6]** O | **74.8 [72.7, 76.9]** O | 72.0 [70.2, 73.8] O | 72.1 [70.4, 73.8] O | 72.1 [70.8, 73.4] O | 71.9 [70.7, 73.2] O |
| 640 ms | **65.0 [63.6, 66.4]** | 64.4 [62.9, 65.9] C | 62.9 [61.3, 64.5] U | **66.7 [64.9, 68.5]** U | **64.0 [61.6, 66.3]** O | **67.9 [65.5, 70.3]** O | 62.5 [60.9, 64.1] U | **65.8 [64.2, 67.5]** UO | **67.3 [65.4, 69.1]** O | **68.1 [65.9, 70.3]** O | 62.7 [61.7, 63.7] C | **64.1 [60.0, 68.3]** S | **64.8 [63.4, 66.3]** C | **65.2 [63.9, 66.5]** O |

## ASR delay 0 ms, HEA at ERC~15

| horizon | F0 logit head | F1 state MLP | F3s L0/A3, 3 ep | F3s L6/A3, 3 ep | F3s L0/A3, long | F3s L6/A3, long | F3c L0, 3 ep | F3c L0, long | F3c L6, long | F3s L6/A3, long, T-LM init | F3c L0, long, T-LM init | F3c L0, long, T-LM init + probe | F3c adapter P, frozen T-LM | F3c adapter PL, frozen T-LM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 240 ms | 72.8 [71.8, 73.8] | 78.0 [77.1, 79.0] C | **88.3 [87.1, 89.6]** C | 83.3 [82.2, 84.4] C | **90.1 [88.8, 91.3]** C | 84.9 [82.8, 87.0] C | **84.1 [79.4, 88.9]** S | 87.1 [85.8, 88.4] C | 83.8 [82.3, 85.3] C | 82.5 [81.1, 83.9] O | 84.9 [81.9, 88.0] C | 83.5 [80.1, 86.8] C | 85.9 [83.1, 88.6] C | 83.2 [79.2, 87.2] S |
| 320 ms | 69.0 [67.9, 70.1] | 71.3 [70.1, 72.4] C | **75.7 [71.8, 79.5]** C | **74.1 [71.8, 76.4]** C | **77.9 [76.3, 79.5]** C | **75.8 [73.4, 78.2]** O | 73.7 [71.3, 76.1] C | **76.8 [73.0, 80.6]** C | **75.4 [72.9, 77.8]** C | **75.9 [74.6, 77.2]** O | **77.6 [73.9, 81.2]** C | **75.1 [73.9, 76.3]** C | 72.5 [70.7, 74.4] C | 70.5 [67.2, 73.8] C |
| 480 ms | 57.4 [55.8, 59.0] | 58.4 [56.9, 60.0] C | 53.2 [51.8, 54.7] U | 60.2 [58.2, 62.2] U | 55.8 [53.9, 57.7] O | **62.9 [60.7, 65.0]** O | 53.5 [51.9, 55.1] U | 58.2 [56.9, 59.6] O | **63.6 [62.4, 64.8]** O | **63.0 [61.1, 64.9]** O | 58.1 [55.0, 61.2] O | 59.9 [58.8, 61.0] O | 57.2 [55.8, 58.7] O | 58.1 [56.1, 60.1] O |
| 640 ms | 47.8 [46.5, 49.0] | 48.2 [46.1, 50.2] C | 44.3 [43.1, 45.5] U | 51.2 [49.5, 52.8] U | 47.4 [45.9, 48.8] O | **54.0 [52.5, 55.6]** O | 43.0 [40.9, 45.1] U | 49.6 [48.1, 51.0] UO | **54.8 [53.2, 56.4]** O | **53.4 [52.3, 54.5]** O | 46.0 [44.9, 47.1] C | 47.8 [42.7, 53.0] S | 47.6 [46.1, 49.2] C | 49.1 [48.1, 50.1] O |

## ASR delay 0 ms, HEA at ERC~10

| horizon | F0 logit head | F1 state MLP | F3s L0/A3, 3 ep | F3s L6/A3, 3 ep | F3s L0/A3, long | F3s L6/A3, long | F3c L0, 3 ep | F3c L0, long | F3c L6, long | F3s L6/A3, long, T-LM init | F3c L0, long, T-LM init | F3c L0, long, T-LM init + probe | F3c adapter P, frozen T-LM | F3c adapter PL, frozen T-LM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 240 ms | 70.4 [69.0, 71.8] | 73.8 [72.8, 74.9] C | **82.2 [79.1, 85.3]** C | **78.1 [76.3, 80.0]** C | **82.9 [79.8, 86.0]** C | 77.8 [76.2, 79.3] C | **78.2 [74.7, 81.8]** S | **81.9 [80.1, 83.6]** C | **79.1 [77.1, 81.1]** C | 77.5 [75.6, 79.3] O | **80.2 [77.3, 83.1]** C | 78.6 [77.5, 79.7] C | **80.0 [76.5, 83.5]** C | **76.6 [73.2, 80.0]** S |
| 320 ms | 61.2 [60.0, 62.4] | **64.8 [63.4, 66.3]** C | **65.3 [61.1, 69.6]** C | **66.1 [63.6, 68.6]** C | **68.9 [67.9, 69.8]** C | **68.8 [66.6, 71.1]** O | **65.3 [63.1, 67.6]** C | **68.2 [64.3, 72.1]** C | **67.8 [65.3, 70.4]** C | **69.7 [68.5, 71.0]** O | **70.8 [66.1, 75.4]** C | **68.0 [66.5, 69.6]** C | 62.6 [59.3, 65.9] C | 62.7 [59.5, 65.9] C |
| 480 ms | 44.8 [43.7, 45.9] | 46.9 [45.5, 48.3] C | 41.9 [40.4, 43.4] U | 48.5 [46.8, 50.1] U | 44.6 [43.0, 46.2] O | **51.8 [50.5, 53.0]** O | 41.4 [39.9, 43.0] U | 47.3 [44.9, 49.7] O | **53.3 [52.0, 54.5]** O | **52.7 [51.4, 53.9]** O | 46.6 [42.5, 50.7] O | 49.5 [47.7, 51.3] O | 44.5 [43.0, 45.9] O | 45.9 [43.8, 48.0] O |
| 640 ms | 37.0 [35.8, 38.2] | 35.4 [34.1, 36.7] C | 32.1 [30.4, 33.8] U | 38.8 [37.0, 40.6] U | 35.0 [33.7, 36.3] O | **41.9 [40.7, 43.0]** O | 29.7 [28.7, 30.7] U | 37.2 [36.0, 38.5] UO | **43.2 [42.1, 44.3]** O | **41.1 [39.9, 42.2]** O | 34.7 [33.6, 35.8] C | 36.4 [31.6, 41.2] S | 35.1 [33.9, 36.3] C | 36.9 [35.9, 38.0] O |

## Training state per system and horizon (delay 0), with the per-seed counts behind the code

- **F1 state MLP**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.1)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.3)
  - 480 ms: C (0/3 seeds selected one of the last two checks, 1/3 with a rising dev loss, seed sd 0.6)
  - 640 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.8)
- **F3s L0/A3, 3 ep**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.5)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 1.9)
  - 480 ms: U (3/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.4)
  - 640 ms: U (3/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.3)
- **F3s L6/A3, 3 ep**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.4)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 1.1)
  - 480 ms: U (2/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.6)
  - 640 ms: U (3/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.6)
- **F3s L0/A3, long**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.6)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 1/3 with a rising dev loss, seed sd 0.7)
  - 480 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.7)
  - 640 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.4)
- **F3s L6/A3, long**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.7)
  - 320 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 1.1)
  - 480 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.9)
  - 640 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.4)
- **F3c L0, 3 ep**
  - 240 ms: S (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 2.4)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 1.1)
  - 480 ms: U (3/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.4)
  - 640 ms: U (3/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.9)
- **F3c L0, long**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.6)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 1.9)
  - 480 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.5)
  - 640 ms: UO (2/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.6)
- **F3c L6, long**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.4)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 1.2)
  - 480 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.3)
  - 640 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.6)
- **F3s L6/A3, long, T-LM init**
  - 240 ms: O (0/3 seeds selected one of the last two checks, 2/3 with a rising dev loss, seed sd 0.6)
  - 320 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.5)
  - 480 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.8)
  - 640 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.3)
- **F3c L0, long, T-LM init**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 1.5)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 1/3 with a rising dev loss, seed sd 1.8)
  - 480 ms: O (0/3 seeds selected one of the last two checks, 2/3 with a rising dev loss, seed sd 1.5)
  - 640 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.0)
- **F3c L0, long, T-LM init + probe**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 1.7)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.4)
  - 480 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.2)
  - 640 ms: S (0/3 seeds selected one of the last two checks, 1/3 with a rising dev loss, seed sd 2.6)
- **F3c adapter P, frozen T-LM**
  - 240 ms: C (0/3 seeds selected one of the last two checks, 1/3 with a rising dev loss, seed sd 1.3)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 1/3 with a rising dev loss, seed sd 0.8)
  - 480 ms: O (1/3 seeds selected one of the last two checks, 2/3 with a rising dev loss, seed sd 0.4)
  - 640 ms: C (0/3 seeds selected one of the last two checks, 0/3 with a rising dev loss, seed sd 0.5)
- **F3c adapter PL, frozen T-LM**
  - 240 ms: S (0/3 seeds selected one of the last two checks, 1/3 with a rising dev loss, seed sd 2.0)
  - 320 ms: C (0/3 seeds selected one of the last two checks, 1/3 with a rising dev loss, seed sd 1.6)
  - 480 ms: O (1/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.9)
  - 640 ms: O (0/3 seeds selected one of the last two checks, 3/3 with a rising dev loss, seed sd 0.1)

## Caveats that no code captures

- F3s trains on out-of-fold audio states (fold models) and is tested on the bb3200 model's states; F3c (fixed Mimi vectors) has no such mismatch.
- The heads F1 / F2 fitted before 13 Nov 2026 logged no dev loss, so O cannot be detected for them; their patience rule (2 epochs on dev HEA) still applies.
- At 240 ms every head saturates below the 0.01 threshold floor: the ERC 25 column is starred / not comparable there.
- F3s / F3c were data-limited from 320 ms on in the 3-epoch learning curve (learning_curve_slopes.txt); with the long recipe this is to be re-checked.
- The two 3-epoch F3s rows at L0 differ only in the audio block (A6 = final state, A3 = middle block); L6/A3 is the depth-sweep winner at 480 / 640 ms.
- 'T-LM init' columns (tlm_init.txt): the fine-tune starts from the cell's T-LM, which was trained on the same 3,200 dialogues -- its text side is in-sample during the fine-tune, so the audio input gets a weaker training signal than it would on fresh data; a step-0 dev check makes the T-LM itself a checkpoint candidate.
- 'T-LM init + probe' (lpft, tlm_init.txt): the same start with a projection-only probe first and one rate for everything after it; the caveat above still applies.
- 'adapter P / PL' (adapter.txt): the frozen T-LM with the projection (P) or projection + LoRA (PL) at the horizon's block, fitted on the HEAD split like F1 (nothing in-sample, ~0.8-1.4 M trainable parameters); the F3c columns are full fine-tunes of 124 M parameters on the train split.
