"""Fetch the model files of the second streaming recogniser (exp8, ENGINE = nemo_fc<look-ahead>).

    python src/setup/setup_streaming_asr.py                 # the 480 ms look-ahead model
    python src/setup/setup_streaming_asr.py --lookahead 80 480 1040

The model is NVIDIA's cache-aware streaming FastConformer, transducer decoder (stt_en_fastconformer_hybrid_large_streaming_multi,
114 M parameters, CC-BY-4.0; Noroozi et al., arXiv 2312.17279), one ONNX export per look-ahead made by the k2 project for its
sherpa-onnx runtime (github.com/k2-fsa/sherpa-onnx, release tag asr-models, 450 MB per archive).  Each archive is checked
against the sha256 below (the files as published on 8 Jul 2025) and unpacked into data/asr_models/<archive name>/
{encoder.onnx, decoder.onnx, joiner.onnx, tokens.txt}; an archive that is already unpacked is skipped.
"""
import argparse
import hashlib
import os
import shutil
import tarfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{name}.tar.bz2"
NAME = "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-{ms}ms"
SHA256 = {80: "12bfa42d66a90bc1a4aaf71b64ac66c6bf49fe16afa6ad297b49a2db739e85ec",
          480: "e9995c0c2a80fd52cb13e4d03950cd69d256471a0f5993272753e8a6d4fc75b1",
          1040: "59047bcaa2aa24c60994fbab6d6974e478d2c9cecf0eabaca2e6b358cd99e717"}
FILES = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")


def model_dir(ms):
    return os.path.join(ROOT, "data", "asr_models", NAME.format(ms=ms))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(ms):
    name, out = NAME.format(ms=ms), model_dir(ms)
    if all(os.path.exists(os.path.join(out, f)) for f in FILES):
        print(f"data/asr_models/{name}/: already there")
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tar = out + ".tar.bz2"
    if not os.path.exists(tar):
        print(f"downloading {URL.format(name=name)}")
        urllib.request.urlretrieve(URL.format(name=name), tar + ".part")
        os.replace(tar + ".part", tar)
    got = sha256(tar)
    assert got == SHA256[ms], f"{tar}: sha256 {got}, expected {SHA256[ms]} (delete the file and run again)"
    tmp = out + ".unpack"   # a new, empty folder: only plain files of the archive's own top folder are written
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with tarfile.open(tar, "r:bz2") as t:
        for m in t:
            parts = m.name.split("/")
            if m.isfile() and parts[0] == name and ".." not in parts and not os.path.isabs(m.name):
                dst = os.path.join(tmp, *parts[1:])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with t.extractfile(m) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
    missing = [f for f in FILES if not os.path.exists(os.path.join(tmp, f))]
    assert not missing, f"{tar}: {missing} not in the archive"
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    os.remove(tar)
    print(f"data/asr_models/{name}/: " + ", ".join(f"{f} {os.path.getsize(os.path.join(out, f)) / 1e6:.1f} MB" for f in FILES))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lookahead", type=int, nargs="+", default=[480], choices=sorted(SHA256), help="look-ahead(s) in ms")
    args = ap.parse_args()
    for ms in args.lookahead:
        fetch(ms)


if __name__ == "__main__":
    main()
