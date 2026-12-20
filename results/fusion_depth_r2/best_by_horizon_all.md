# Best system per horizon: HEA at the matched ERC target, mean over seeds, with a 95 % interval = mean +- sqrt(hw^2 + (1.96 sd)^2), where
# hw is the half-width of seed 0's bootstrap CI over the 984 test dialogues and sd the spread over seeds (0 for single-seed systems):
# test-set sampling and training randomness together.  **Bold** = the best mean and every system whose interval overlaps the best
# system's interval (a tie the data cannot resolve).  '*' = budget not reachable (ERC off by > 2).
# F3s / F3c are data-limited from 320 ms on (learning_curve_slopes.txt): their losses there are not a verdict on early fusion.

## ASR delay 0 ms, HEA at ERC~25

| horizon | audio only | T-LM only | F0 logit head | F1 state MLP | F2 window transformer | F3s: audio state in LM | F3c: codec in LM |
|---|---|---|---|---|---|---|---|
| 240 ms | 84.0 [83.2, 84.8] | 73.2 [72.2, 74.2] | 77.9 [77.1, 78.7] | 83.4 [81.7, 85.1] | 86.1 [82.8, 89.4] | **94.8 [92.5, 97.0]** | **92.3 [91.2, 93.3]** |
| 320 ms | 76.1 [75.0, 77.1] | 71.7 [70.2, 73.2] | 75.6 [74.5, 76.7] | 77.9 [76.4, 79.5] | 75.2 [73.6, 76.9] | **81.9 [76.9, 86.9]** | **84.9 [81.2, 88.6]** |
| 480 ms | 64.7 [63.7, 65.8] | 66.3 [65.3, 67.3] | 68.8 [67.8, 69.8] | 70.0 [68.6, 71.4] | 69.2 [67.0, 71.4] | 67.2 [64.5, 69.8] | **73.9 [72.0, 75.7]** |
| 640 ms | 56.8 [55.6, 57.9] | 62.7 [61.7, 63.7] | **65.0 [63.6, 66.4]** | **64.4 [62.9, 65.9]** | **64.5 [62.7, 66.4]** | 59.7 [56.6, 62.8] | **65.8 [64.2, 67.5]** |

## ASR delay 0 ms, HEA at ERC~15

| horizon | audio only | T-LM only | F0 logit head | F1 state MLP | F2 window transformer | F3s: audio state in LM | F3c: codec in LM |
|---|---|---|---|---|---|---|---|
| 240 ms | 75.9 [75.0, 76.9] | 61.3 [60.2, 62.3] | 72.8 [71.8, 73.8] | 78.0 [77.1, 79.0] | 76.6 [75.5, 77.7] | **87.6 [83.6, 91.7]** | **87.1 [85.8, 88.4]** |
| 320 ms | 67.0 [66.0, 68.0] | 58.0 [56.2, 59.8] | 69.0 [67.9, 70.1] | 71.3 [70.1, 72.4] | 69.6 [68.3, 70.8] | **70.7 [64.8, 76.7]** | **76.8 [73.0, 80.6]** |
| 480 ms | 49.4 [48.0, 50.8] | 51.6 [50.5, 52.7] | **57.4 [55.8, 59.0]** | **58.4 [56.9, 60.0]** | **57.1 [54.3, 59.9]** | 48.5 [45.3, 51.7] | **58.2 [56.9, 59.6]** |
| 640 ms | 39.8 [38.6, 41.0] | 46.0 [45.0, 47.0] | **47.8 [46.5, 49.0]** | **48.2 [46.1, 50.2]** | **47.7 [46.1, 49.2]** | 40.6 [39.0, 42.2] | **49.6 [48.1, 51.0]** |

## ASR delay 0 ms, HEA at ERC~10

| horizon | audio only | T-LM only | F0 logit head | F1 state MLP | F2 window transformer | F3s: audio state in LM | F3c: codec in LM |
|---|---|---|---|---|---|---|---|
| 240 ms | 69.7 [68.7, 70.7] | 50.6 [48.7, 52.5] | 70.4 [69.0, 71.8] | 73.8 [72.8, 74.9] | 71.9 [69.9, 73.9] | **80.3 [75.6, 85.0]** | **81.9 [80.1, 83.6]** |
| 320 ms | 60.2 [59.0, 61.4] | 46.3 [44.5, 48.1] | 61.2 [60.0, 62.4] | **64.8 [63.4, 66.3]** | **62.5 [60.7, 64.4]** | 59.1 [54.2, 64.0] | **68.2 [64.3, 72.1]** |
| 480 ms | 36.5 [35.4, 37.6] | 40.5 [39.0, 42.0] | **44.8 [43.7, 45.9]** | **46.9 [45.5, 48.3]** | **44.5 [43.2, 45.8]** | 35.8 [34.0, 37.6] | **47.3 [44.9, 49.7]** |
| 640 ms | 26.7 [25.5, 27.9] | 34.7 [33.6, 35.9] | **37.0 [35.8, 38.2]** | **35.4 [34.1, 36.7]** | **36.1 [34.5, 37.7]** | 27.4 [25.8, 29.0] | **37.2 [36.0, 38.5]** |

