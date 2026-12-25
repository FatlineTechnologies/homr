#!/usr/bin/env bash
# Builds the page reader's native library (cpp/) with OpenCV's core and imgproc linked in, and nothing else of OpenCV.
#
#   android/homr/build-native.sh linux     for the desktop check, with the system's g++
#   android/homr/build-native.sh android   for the phone (arm64), with the NDK
#   android/homr/build-native.sh x86_64    for the emulator on a PC, with the NDK
#
# Run fetch.sh first. OpenCV is built once into tools/opencv/<target> (gitignored); the library goes to
# build/homr/linux/libhumhomr.so or build/homr/android/<abi>/libhumhomr.so.
set -euo pipefail
cd "$(dirname "$0")/../.."
TARGET=${1:?linux, android or x86_64}
SDK=${ANDROID_HOME:-$HOME/Android/Sdk}
CMAKE=$SDK/cmake/3.22.1/bin
NDK=$SDK/ndk/27.0.12077973
CV=$PWD/tools/opencv/$TARGET
case $TARGET in
  linux) OUT=$PWD/build/homr/linux ;;
  android) ABI=arm64-v8a ;;
  x86_64) ABI=x86_64 ;;
  *) echo "linux, android or x86_64"; exit 1 ;;
esac
ARGS=()
if [ -n "${ABI:-}" ]; then
  OUT=$PWD/build/homr/android/$ABI
  ARGS=(-DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" -DANDROID_ABI="$ABI"
        -DANDROID_PLATFORM=android-26 -DANDROID_STL=c++_static)
fi
WORK=$PWD/build/homr/work-$TARGET
mkdir -p "$OUT"
ARGS+=(-G Ninja -DCMAKE_MAKE_PROGRAM="$CMAKE/ninja" -DCMAKE_BUILD_TYPE=Release)

# KleidiCV is off: OpenCV's configure would download it, checked by MD5 only. With it off, configure downloads nothing.
CV_ARGS=(-DBUILD_LIST=core,imgproc -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_ZLIB=ON
  -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF
  -DBUILD_ANDROID_PROJECTS=OFF -DBUILD_ANDROID_EXAMPLES=OFF -DWITH_OPENCL=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_KLEIDICV=OFF
  -DWITH_WEBP=OFF -DWITH_JPEG=OFF -DWITH_PNG=OFF -DWITH_TIFF=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF
  -DWITH_EIGEN=OFF -DWITH_LAPACK=OFF -DWITH_PROTOBUF=OFF -DWITH_ADE=OFF -DCMAKE_CXX_FLAGS="-ffunction-sections -fdata-sections")
# .done holds the options it was built with: others, and it is built afresh.
if [ "$(cat "$CV/.done" 2>/dev/null)" != "${CV_ARGS[*]}" ]; then
  rm -rf "$CV"
  "$CMAKE/cmake" -S tools/opencv/src-5.1.0 -B "$CV/build" "${ARGS[@]}" -DCMAKE_INSTALL_PREFIX="$CV" "${CV_ARGS[@]}"
  if grep -q '^HAVE_KLEIDICV.*=\(1\|ON\)' "$CV/build/CMakeCache.txt" || [ -d "$CV/build/3rdparty/kleidicv" ]; then
    echo "OpenCV was configured with KleidiCV" >&2; exit 1
  fi
  "$CMAKE/cmake" --build "$CV/build" -j 4 --target install
  echo "${CV_ARGS[*]}" > "$CV/.done"
fi
"$CMAKE/cmake" -S android/homr/cpp -B "$WORK" "${ARGS[@]}" -DOpenCV_DIR="$(dirname "$(find "$CV" -name OpenCVConfig.cmake -not -path '*/build/*' | head -1)")" \
  -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH
"$CMAKE/cmake" --build "$WORK" -j 4
cp "$WORK/libhumhomr.so" "$OUT/"
[ "$TARGET" = linux ] || "$NDK"/toolchains/llvm/prebuilt/linux-x86_64/bin/llvm-strip "$OUT/libhumhomr.so"
ls -l "$OUT/libhumhomr.so"
