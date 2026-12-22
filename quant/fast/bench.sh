#!/bin/bash
# Rotating private weight sample. Run outside a live service on one G4.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
sample=${1:?supply replay.bin}
out=${2:?supply fresh private output directory}
mkdir "$out"
c++ -std=c++20 -O3 -march=native "$here/sample.cpp" -o "$out/sample"
nvcc -std=c++20 -arch=sm_120 -O3 -lineinfo "$here/bench.cu" "$here/../../basalt/src/fmx/device.cu" -o "$out/bench"
# Match the 22-key storage scan. In a short hardware retest supply one or
# more layouts as additional arguments.
shift 2
layouts=(2-1024-10 2-512-10 2-512-11 2-512-12 2-1024-9 2-1024-11 2-1024-12
         4-1024-10 4-1024-11 4-1024-12 4-512-11 4-512-12 4-2048-11
         2-640-10 2-768-10 2-1152-10 2-1280-10 2-1536-10 2-768-11 2-1152-11 2-1280-11 2-1536-11)
if (( $# )); then layouts=("$@"); fi
for layout in "${layouts[@]}"; do
    [[ "$layout" =~ ^(2|4)-[0-9]+-(9|10|11|12)$ ]]
    IFS=- read -r width length bits <<< "$layout"
    "$out/sample" "$sample" "$out/s$layout" "$width" "$length" "$bits" | tee "$out/size-$layout"
    for variant in 0 1 2; do
        if (( variant == 2 && (bits == 12 || 1105920 % (length * 8) != 0) )); then continue; fi
        FASTMX_KERNEL=$variant "$out/bench" "$sample" "$out/s$layout" | tee "$out/bench-$layout-$variant"
    done
done
