#!/bin/bash
# Isolated test filesystem only. Rebuild the C4N layout from the native
# reference on this guest and compare every shard before publishing a marker.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
base=/mnt/ds41
mountpoint -q "$base"
dst=$base/prepared-exact
test ! -e "$dst"
bin=$(mktemp -d)
g++ -O3 -march=native -std=c++20 -fopenmp "$here/prepare.cpp" -o "$bin/prepare"
"$bin/prepare" "$base/reference" /opt/basalt/data/profiles/deepseek41-40x384.prof \
    "$here/../results/contexts.txt" "$dst" exact
cd "$dst"
test "$(wc -l < "$here/../results/exact.sha256")" -eq 40
xargs -P 8 -n 2 bash -c 'printf "%s  %s\n" "$1" "$2" | sha256sum -c -' _ \
    < "$here/../results/exact.sha256" | tee "$base/exact-verify.log"
sync -f .
echo exact > complete
