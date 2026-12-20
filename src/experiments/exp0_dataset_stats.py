"""exp0 — SpokenWOZ dataset statistics (the report's dataset section)

WHAT      Counts and durations of dialogues / turns / words per split, domains, audio format; and what the word
          timestamps are (ASR segment padding vs the VAD-refined turn, contiguity of adjacent words, the per-turn
          duration unit, the gap distribution).
HOW       Pure reading of the transcripts (data.json) and of the audio pipeline's VAD-processed test set.
REQUIRES  data/SpokenWOZ_full/ (src/setup/prepare_spokenwoz.py); stage "word_timing" also needs
          data/dump_full/spokenwoz/processed_test.json, written by exp1 (the audio run over the full test set).
MODELS    none.
OUTPUTS   results/dataset/spokenwoz_stats.txt
          results/dataset/word_timing_stats.txt
RUN       python src/experiments/exp0_dataset_stats.py            (~2 min on a laptop)
          python src/experiments/exp0_dataset_stats.py --stages stats
"""

import os
import sys

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from src.common.experiment import settings, stage  # noqa: E402
from src.common.paths import read_ids  # noqa: E402

# ============================== SETTINGS (edit here) ==============================
STAGES = ["stats", "word_timing"]
DATA_FULL = "data/SpokenWOZ_full"  # layout made by src/setup/prepare_spokenwoz.py
PINNED_IDS = "results/selected_50_dialogues.txt"  # the 50-dialogue subset reported alongside the full test set
PROCESSED_TEST = "data/dump_full/spokenwoz/processed_test.json"  # VAD-refined turn bounds of the test set (from exp1)
OUT_DIR = "results/dataset"
# ==================================================================================


def main():
    stages, _ = settings(globals(), __doc__)
    os.makedirs(OUT_DIR, exist_ok=True)
    if stage("stats", stages):
        from src.analysis.dataset_stats import spokenwoz_stats

        print(
            spokenwoz_stats(
                DATA_FULL,
                read_ids(PINNED_IDS),
                os.path.join(OUT_DIR, "spokenwoz_stats.txt"),
            )
        )
    if stage("word_timing", stages):
        from src.analysis.word_timing import word_timing_stats

        print(
            word_timing_stats(
                os.path.join(DATA_FULL, "text_5700_test", "data.json"),
                PROCESSED_TEST,
                os.path.join(OUT_DIR, "word_timing_stats.txt"),
            )
        )


if __name__ == "__main__":
    main()
