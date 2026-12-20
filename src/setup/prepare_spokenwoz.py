"""Download SpokenWOZ from Hugging Face and lay it out the way every script in this repo expects.

    python src/setup/prepare_spokenwoz.py                 # test audio + test text + train/dev text (~2.5 GB download)
    python src/setup/prepare_spokenwoz.py --train-audio   # additionally the 10.3 GB train/dev audio (needed only for
                                                        #   the VAD turn bounds of the T-LM training set and the
                                                        #   train-split fusion head)

Layout produced (all paths relative to the repository root; run from there):

    data/SpokenWOZ_full/audio_5700_test/<id>.wav           1,000 test dialogues, stereo 8 kHz (ch0 user, ch1 system)
    data/SpokenWOZ_full/text_5700_test/data.json           1,000 test transcripts, word-level BeginTime/EndTime (ms)
    data/SpokenWOZ_full/text_5700_train_dev/data.json      4,700 train + dev transcripts
    data/SpokenWOZ_full/text_5700_train_dev/valListFile.json   the 500 dev ids
    data/SpokenWOZ_full/audio_5700_train_dev/<id>.wav      (--train-audio) 4,700 train + dev dialogues
    data/SpokenWOZ/        the "pinned 50" view used for the quick local runs: audio_5700_test/ holds links to the
                           50 dialogues of results/selected_50_dialogues.txt, text_5700_test/data.json their
                           transcripts, text_5700_test/data.full.json and text_5700_train_dev link to the full copies.

Sources: ssz1111/SpokenWOZ-Test-Audio-Fixed, ssz1111/SpokenWOZ-Test-Text-Fixed, ssz1111/SpokenWOZ-Train-Text,
ssz1111/SpokenWOZ-Train-Audio (Hugging Face datasets).  Re-running is cheap: downloads are cached by huggingface_hub
and every step is skipped when its output already exists.
"""
import argparse
import json
import os
import shutil
import tarfile
import zipfile

from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
FULL = os.path.join(ROOT, "data", "SpokenWOZ_full")
PINNED = os.path.join(ROOT, "data", "SpokenWOZ")
PINNED_IDS = os.path.join(ROOT, "results", "selected_50_dialogues.txt")


def fetch(repo, filename):
    return hf_hub_download(repo, filename, repo_type="dataset")


def copy_if_missing(src, dst):
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        print("wrote", os.path.relpath(dst, ROOT))


def link_if_missing(target, link):
    if not os.path.lexists(link):
        os.makedirs(os.path.dirname(link), exist_ok=True)
        os.symlink(os.path.relpath(target, os.path.dirname(link)), link)


def wav_count(d):
    return len([f for f in os.listdir(d) if f.endswith(".wav")]) if os.path.isdir(d) else 0


def extract_audio(repo, filename, member_dir, n_expected):
    """Download the archive only if the wavs are not already extracted (the archives are 2.2 / 10.3 GB)."""
    out = os.path.join(FULL, member_dir)
    if wav_count(out) >= n_expected:
        print(f"{os.path.relpath(out, ROOT)}: {wav_count(out)} wavs, skipping download + extraction")
        return
    archive = fetch(repo, filename)
    print(f"extracting {archive} -> {os.path.relpath(FULL, ROOT)}/ ...")
    if archive.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(FULL, members=[m for m in z.namelist() if m.startswith(member_dir + "/") and m.endswith(".wav")])
    else:
        with tarfile.open(archive) as t:
            t.extractall(FULL, members=[m for m in t.getmembers() if m.name.startswith(member_dir + "/") and m.name.endswith(".wav")])
    print(f"{os.path.relpath(out, ROOT)}: {wav_count(out)} wavs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-audio", action="store_true", help="also download + extract the 10.3 GB train/dev audio")
    args = ap.parse_args()

    # --- text
    copy_if_missing(fetch("ssz1111/SpokenWOZ-Test-Text-Fixed", "data.json"), os.path.join(FULL, "text_5700_test", "data.json"))
    copy_if_missing(fetch("ssz1111/SpokenWOZ-Test-Text-Fixed", "testListFile.json"), os.path.join(FULL, "text_5700_test", "testListFile.json"))
    copy_if_missing(fetch("ssz1111/SpokenWOZ-Train-Text", "data.json"), os.path.join(FULL, "text_5700_train_dev", "data.json"))
    copy_if_missing(fetch("ssz1111/SpokenWOZ-Train-Text", "valListFile.json"), os.path.join(FULL, "text_5700_train_dev", "valListFile.json"))

    # --- audio
    extract_audio("ssz1111/SpokenWOZ-Test-Audio-Fixed", "audio_5700_test.zip", "audio_5700_test", 1000)
    if args.train_audio:
        extract_audio("ssz1111/SpokenWOZ-Train-Audio", "audio_5700_train_dev.tar.gz", "audio_5700_train_dev", 4700)

    # --- the pinned-50 view
    ids = [l.strip() for l in open(PINNED_IDS) if l.strip()]
    full_test = json.load(open(os.path.join(FULL, "text_5700_test", "data.json")))
    missing = [k for k in ids if k not in full_test]
    assert not missing, f"pinned ids missing from the test transcripts: {missing}"
    pinned_json = os.path.join(PINNED, "text_5700_test", "data.json")
    if not os.path.exists(pinned_json):
        os.makedirs(os.path.dirname(pinned_json), exist_ok=True)
        json.dump({k: full_test[k] for k in ids}, open(pinned_json, "w"))
        print("wrote", os.path.relpath(pinned_json, ROOT), f"({len(ids)} dialogues)")
    link_if_missing(os.path.join(FULL, "text_5700_test", "data.json"), os.path.join(PINNED, "text_5700_test", "data.full.json"))
    link_if_missing(os.path.join(FULL, "text_5700_train_dev"), os.path.join(PINNED, "text_5700_train_dev"))
    for k in ids:
        link_if_missing(os.path.join(FULL, "audio_5700_test", f"{k}.wav"), os.path.join(PINNED, "audio_5700_test", f"{k}.wav"))

    print("\nlayout:")
    for d in ("SpokenWOZ_full/audio_5700_test", "SpokenWOZ_full/audio_5700_train_dev", "SpokenWOZ/audio_5700_test"):
        print(f"  data/{d}: {wav_count(os.path.join(ROOT, 'data', d))} wavs")
    print(f"  data/SpokenWOZ_full/text_5700_test/data.json: {len(full_test)} dialogues")
    print(f"  data/SpokenWOZ/text_5700_test/data.json: {len(json.load(open(pinned_json)))} dialogues")


if __name__ == "__main__":
    main()
