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
# The decoder homr ships is quantized with ONNX Runtime-only ops; use the fp16 copy from its releases.
DEC=decoder_pytorch_model_509-2293bba14bfea47d9d28411339362af15fce4c31_fp16
if [ ! -f "tools/omr/dl/decoder509/$DEC.onnx" ]; then
  mkdir -p tools/omr/dl/decoder509
  curl -fL -o tools/omr/dl/decoder509/d.zip "https://github.com/liebharc/homr/releases/download/onnx_checkpoints/$DEC.zip"
  (cd tools/omr/dl/decoder509 && unzip -o -q d.zip && rm d.zip)
fi
cp "tools/omr/dl/decoder509/$DEC.onnx" tools/omr/models/decoder.onnx
ls -la tools/omr/models
