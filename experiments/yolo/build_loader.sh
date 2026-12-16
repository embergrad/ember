#!/usr/bin/env bash
# Print only the absolute path so the caller can export OI_LOADER_LIB.
set -euo pipefail
cd "$(dirname "$0")"
dir=$(mktemp -d "${TMPDIR:-/tmp}/oi20-loader.XXXXXXXX")
lib="$dir/oi20-loader.so"
"${CXX:-g++}" -std=c++17 -O3 -march=native -ffp-contract=off -fno-builtin-pow \
    -Wall -Wextra -pthread -fPIC -shared loader.cpp -o "$lib"
realpath "$lib"
