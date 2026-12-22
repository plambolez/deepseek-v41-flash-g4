#!/bin/bash
# A disposable Ubuntu 24.04 CPU VM only. Keep the entire expert section off disk.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
apt-get -o Acquire::Retries=4 update
apt-get -o DPkg::Lock::Timeout=180 -o Acquire::Retries=4 install -y --no-install-recommends g++ python3-requests libcurl4-openssl-dev
mkdir -p /mnt/quant
if mountpoint -q /mnt/quant; then
    test "$(findmnt -rn -o FSTYPE /mnt/quant)" = tmpfs
    exit 0
fi
test -z "$(ls -A /mnt/quant)"
size=280G
if [ "$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)" -gt 600000000 ]; then size=540G; fi
mount -t tmpfs -o size=$size,huge=within_size,mode=1777,nodev,nosuid,noexec tmpfs /mnt/quant
