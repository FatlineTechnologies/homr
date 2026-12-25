#!/bin/sh
# Download OpenCV's official Apple build (Apache 2.0) into tools/opencv (gitignored).
# The app's page reader (Reader/) is a Swift/Objective-C++ port of homr's image steps, which use OpenCV.
set -e
cd "$(dirname "$0")/.."
VER=5.1.0
DIR=tools/opencv
if [ ! -d "$DIR/$VER" ]; then
  mkdir -p "$DIR/dl"
  curl -fL -o "$DIR/dl/opencv-$VER-ios-framework.zip" \
    "https://github.com/opencv/opencv/releases/download/$VER/opencv-$VER-ios-framework.zip"
  mkdir -p "$DIR/$VER"
  (cd "$DIR/$VER" && unzip -q "../dl/opencv-$VER-ios-framework.zip")
  rm "$DIR/dl/opencv-$VER-ios-framework.zip"
fi
ls "$DIR/$VER"
