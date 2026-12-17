#!/usr/bin/env bash
# What the Android (and Linux) note reader needs and git doesn't hold: homr's three networks as
# ONNX, homr's vocabularies and the OpenCV source. Pinned by SHA-256. The same versions as the iPhone's
# (homr 0.7.1's networks, OpenCV 5.1.0; scripts/fetch-models.sh, scripts/fetch-opencv.sh).
# homr's code is AGPL-3.0, its weights CC BY-SA 4.0: see android/HOMR.md.
#
#   android/homr/fetch.sh    into tools/omr/onnx and tools/opencv/src-5.1.0 (both gitignored)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODELS=tools/omr/onnx
OPENCV=tools/opencv/src-5.1.0
HOMR=https://github.com/liebharc/homr/releases/download/onnx_checkpoints
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# get URL SHA256: the checked file, in a new folder of its own; prints its path.
get() {
  local dir; dir=$(mktemp -d "$TMP/XXXXXX")
  curl -fsSL --retry 3 -o "$dir/file" "$1"
  echo "$2  $dir/file" | sha256sum -c --quiet >&2 || { echo "Wrong SHA-256: $1" >&2; exit 1; }
  echo "$dir/file"
}

# model NAME ZIP SHA256: the one .onnx file in homr's zip, as $MODELS/NAME.onnx.
model() {
  [ -f "$MODELS/$1.onnx" ] && return
  local zip; zip=$(get "$HOMR/$2.zip" "$3")
  unzip -p "$zip" "$2.onnx" > "$TMP/$1.onnx"
  mv "$TMP/$1.onnx" "$MODELS/$1.onnx"
}

mkdir -p "$MODELS"
model segnet segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f_fp16 \
  8d05a37fe76829673bc9def0a7caf168e5860aa4d1a8f7ac1b6123aa69fe3d82
model encoder encoder_pytorch_model_509-2293bba14bfea47d9d28411339362af15fce4c31_fp16 \
  d196370cc85b03b8ee72a009b7adf506e7644a2418bda59c1e9dabd863254ee0
# homr's own quantised decoder, which homr runs on CPUs: half the size of the 16-bit one and about three times as fast.
model decoder decoder_pytorch_model_509-2293bba14bfea47d9d28411339362af15fce4c31 \
  3875da31b68c8f4a8a0c875760a6476bf96a7b5bc25d3c020a05610c709dcf64

# homr's vocabularies (index -> token for each decoder output), as scripts/fetch-models.sh writes them.
if [ ! -f "$MODELS/homr-vocab.json" ]; then
  wheel=$(get https://files.pythonhosted.org/packages/66/43/bf958d1b16971cc7b67574cf797b3d2290712d873d632a78c7d6ae46e49a/homr-0.7.1-py3-none-any.whl \
    163a36b3b87a17f47c6deb5edc394573cc42b09418d18c7e9195b1e6133afc25)
  python3 -I - "$wheel" "$MODELS/homr-vocab.json" <<'PY'
import json, sys
sys.path.insert(0, sys.argv[1])  # a wheel is a zip Python can import from
from homr.transformer.configs import Config
c = Config()
inv = lambda d: [k for k, _ in sorted(d.items(), key=lambda kv: kv[1])]
v = {"rhythm": inv(c.rhythm_vocab), "pitch": inv(c.pitch_vocab), "lift": inv(c.lift_vocab),
     "position": inv(c.position_vocab), "articulation": inv(c.articulation_vocab), "slur": inv(c.slur_vocab),
     "bos": c.bos_token, "eos": c.eos_token, "nonote": c.nonote_token, "max_seq_len": c.max_seq_len}
json.dump(v, open(sys.argv[2], "w"), indent=0)
PY
fi

if [ ! -d "$OPENCV" ]; then
  tgz=$(get https://github.com/opencv/opencv/archive/refs/tags/5.1.0.tar.gz 638c1dae7e37e45afea21aa217dc667ad7cf57acc66cdf652c074f1e0e5ad6d2)
  mkdir -p "$TMP/cv" "$(dirname "$OPENCV")"
  tar -xzf "$tgz" -C "$TMP/cv" --strip-components=1
  mv "$TMP/cv" "$OPENCV"
fi
ls -l "$MODELS"
