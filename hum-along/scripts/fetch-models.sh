#!/bin/sh
# Copy homr's three ONNX models from the Mac spike's venv into tools/omr/models (gitignored),
# for scripts/to-coreml.py, which writes the Core ML versions to App/Models (gitignored too).
# homr is AGPL-3.0: fine on Trevor's own phone; see PLAN.md before shipping it anywhere.
set -e
cd "$(dirname "$0")/.."
SRC=tools/omr/homr-venv/lib/python3.11/site-packages/homr
[ -d "$SRC" ] || { echo "No homr venv at $SRC: rerun tools/omr/run-all.sh first"; exit 1; }
mkdir -p tools/omr/models App/Models
cp "$SRC"/segmentation/segnet_*_fp16.onnx tools/omr/models/segnet.onnx
cp "$SRC"/transformer/encoder_*.onnx tools/omr/models/encoder.onnx
cp "$SRC"/transformer/decoder_*.onnx tools/omr/models/decoder.onnx
ls -la tools/omr/models
