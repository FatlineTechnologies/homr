#!/usr/bin/env bash
# What the Android (and Linux) note reader needs and git doesn't hold: homr's three networks as
# ONNX, the decoder rearranged to run faster (faster.py: needs uv, which gets the packages in faster.txt), and the OpenCV
# source. The downloads, those packages too, are checked by SHA-256, and nothing else downloaded is run here. The same
# versions as the iPhone's (homr 0.7.1's networks, OpenCV 5.1.0; scripts/fetch-models.sh, scripts/fetch-opencv.sh).
# homr's code is AGPL-3.0, its weights CC BY-SA 4.0: see android/HOMR.md.
#
#   android/homr/fetch.sh    into tools/omr/onnx (all of it goes into the app), tools/omr/homr and tools/opencv/src-5.1.0 (gitignored)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODELS=tools/omr/onnx
HOMRS=tools/omr/homr # the decoder as homr has it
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

# model NAME ZIP SHA256 [DIR]: the one .onnx file in homr's zip, as DIR/NAME.onnx.
model() {
  local dir=${4:-$MODELS}
  [ -f "$dir/$1.onnx" ] && return
  local zip; zip=$(get "$HOMR/$2.zip" "$3")
  unzip -p "$zip" "$2.onnx" > "$TMP/$1.onnx"
  mv "$TMP/$1.onnx" "$dir/$1.onnx"
}

mkdir -p "$MODELS" "$HOMRS"
[ ! -f "$MODELS/decoder.onnx" ] || mv "$MODELS/decoder.onnx" "$HOMRS/" # where it was before faster.py
model segnet segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f_fp16 \
  8d05a37fe76829673bc9def0a7caf168e5860aa4d1a8f7ac1b6123aa69fe3d82
model encoder encoder_pytorch_model_509-2293bba14bfea47d9d28411339362af15fce4c31_fp16 \
  d196370cc85b03b8ee72a009b7adf506e7644a2418bda59c1e9dabd863254ee0
# homr's own quantised decoder, which homr runs on CPUs: half the size of the 16-bit one and about three times as fast.
model decoder decoder_pytorch_model_509-2293bba14bfea47d9d28411339362af15fce4c31 \
  3875da31b68c8f4a8a0c875760a6476bf96a7b5bc25d3c020a05610c709dcf64 "$HOMRS"
uv venv -q --python 3.12 "$TMP/venv"
uv pip install -q --python "$TMP/venv/bin/python" --require-hashes --only-binary :all: -r android/homr/faster.txt
"$TMP/venv/bin/python" -I android/homr/faster.py "$HOMRS/decoder.onnx" "$TMP"
sha256sum -c --quiet >&2 <<EOF || { echo "faster.py made other files than it did when they were checked" >&2; exit 1; }
15533c8cc67f655554411ad40f9fc318dee98987f623d98f961b93a5a2188e6e  $TMP/decoder-staff.onnx
48e2e77866b8ec3a794ded7a190dd21311cc83e2bfc621cc827253bfa6390ecf  $TMP/decoder-step.onnx
EOF
mv "$TMP"/decoder-{staff,step}.onnx "$MODELS/"

# homr's vocabularies (index -> token for each decoder output): the file scripts/fetch-models.sh writes from homr 0.7.1,
# kept here, so that nothing downloaded has to be run to get it.
cp android/homr/homr-vocab.json "$MODELS/homr-vocab.json"

if [ ! -d "$OPENCV" ]; then
  tgz=$(get https://github.com/opencv/opencv/archive/refs/tags/5.1.0.tar.gz 638c1dae7e37e45afea21aa217dc667ad7cf57acc66cdf652c074f1e0e5ad6d2)
  mkdir -p "$TMP/cv" "$(dirname "$OPENCV")"
  tar -xzf "$tgz" -C "$TMP/cv" --strip-components=1
  mv "$TMP/cv" "$OPENCV"
fi
ls -l "$MODELS"
