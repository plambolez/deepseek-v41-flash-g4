#!/usr/bin/env bash
# Existing regular file on verified scratch only. No raw devices or writes.
set -euo pipefail
if [[ $# != 2 || ! -f $1 || ! -r $1 || ! -d $2 || ! -w $2 ]]; then
    echo "usage: bash read-sweep.sh EXISTING_FILE RESULTS_DIRECTORY" >&2
    exit 2
fi
input=$(realpath -- "$1")
# fio treats colon as a file separator and expands special characters.
if [[ ! $input =~ ^/[a-zA-Z0-9._/-]+$ ]]; then
    echo "Use a simple absolute path with letters, numbers, /, _, - and ." >&2
    exit 2
fi
size=$(stat -Lc %s -- "$input")
allocated=$((512 * $(stat -Lc %b -- "$input")))
if (( size < 1073741824 || size > allocated )); then
    echo "Need a non-sparse file of at least 1 GiB with written data." >&2
    exit 2
fi
version=$(fio --version)
if [[ $version != fio-3.* ]]; then
    echo "Expected Flexible I/O Tester 3.x, got $version" >&2
    exit 2
fi
out=$(mktemp -d -- "$2/reads.XXXXXXXX")
echo "Results in $out"
{
    uname -srmo
    echo "$version"
    echo "logical_bytes=$size estimated_allocated=$allocated"
    findmnt -T "$input" -no SOURCE,FSTYPE,OPTIONS
    grep -E '^(Cpus|Mems)_allowed_list' /proc/self/status
    ulimit -l
} >"$out/guest.txt"
run_read() {
    local label=$1
    shift
    local args=(--readonly --allow_file_create=0 --invalidate=0 --ioengine=io_uring
                --direct=1 --filename="$input" --time_based --runtime=15 --ramp_time=3
                --size="$((size / 1048576))m" --numjobs=1 --randseed=4812 --norandommap=1
                --lat_percentiles=1 --clat_percentiles=1 --percentile_list=50:95:99:99.9
                --output-format=json --output="$out/$label.json" "$@")
    printf '%q ' fio "${args[@]}" >>"$out/commands"
    printf '\n' >>"$out/commands"
    cat /proc/diskstats >"$out/$label.before"
    fio "${args[@]}"
    cat /proc/diskstats >"$out/$label.after"
}
for depth in 1 4 16 64; do
    run_read "small-$depth" --name=small --rw=randread --bs=4k --iodepth="$depth"
    run_read "burst-$depth" --name=burst --rw=randread:8 --rw_sequencer=sequential \
        --bs=1m --iodepth="$depth"
done
run_read mixed --name=small --rw=randread --bs=4k --iodepth=4 \
    --name=burst --rw=randread:8 --rw_sequencer=sequential --bs=1m --iodepth=16
