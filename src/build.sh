#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$OS" = "Darwin" ]; then
  if [ "$ARCH" = "arm64" ]; then
    ARCH_FLAGS="-mcpu=native"
  else
    ARCH_FLAGS="-march=native"
  fi
  c++ -O3 $ARCH_FLAGS -ffast-math -fno-finite-math-only -std=c++17 \
    -dynamiclib -fPIC -install_name @rpath/librast.dylib -o librast.dylib rast.cpp
  echo "Built src/librast.dylib ($OS $ARCH)"
else
  g++ -O3 -march=native -ffast-math -fno-finite-math-only -std=c++17 \
    -shared -fPIC -o librast.so rast.cpp
  echo "Built src/librast.so ($OS $ARCH)"
fi
