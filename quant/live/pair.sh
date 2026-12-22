#!/bin/bash
# Paired controls on one isolated G4 with a trained, checked local archive.
# Start a single job manually. Tee stdout over SSH to retain progress.
set -euo pipefail
umask 077
root=/mnt/ds41
export MX_WORKERS=1 MX_TIMING=1
unset MX_ALIGNED MX_BATCH MX_NATIVE_SET MX_EVEN
ref=$root/diag01/routes.txt
trial() {
    local mode=$1 tag=$2
    printf 'BEGIN %s\n' "$tag"
    python3 -uB quant/live/trial.py "$mode" "$tag" | tee "$root/$tag.jsonl"
    wc -l "$root/$tag/routes.txt" "$root/$tag/timing.csv" >&2
    printf 'END %s\n' "$tag"
}
if [ ! -e "$ref" ]; then trial prepared diag01; fi
# Public fixtures terminate deterministically, held fixed throughout.
test "$(wc -l < "$ref")" -eq 9546
for tag in "$@"; do
    case "$tag" in
        oracle*) MX_NATIVE_SET=$ref trial oracle "$tag" ;;
        aligned*) MX_ALIGNED=1 MX_BATCH=1 trial prepared "$tag" ;;
        even*) MX_EVEN=1 MX_ALIGNED=1 MX_BATCH=1 trial prepared "$tag" ;;
        diag*) trial prepared "$tag" ;;
        *) echo "unknown sample $tag" >&2; exit 1 ;;
    esac
done
