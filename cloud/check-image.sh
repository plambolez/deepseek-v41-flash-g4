#!/bin/bash
# Temporary CPU-only boot / environment check. Do not initialize any storage.
set -Eeuo pipefail
trap 'echo "DS41 SMOKE FAILED line $LINENO" > /dev/ttyS0' ERR
exec > /dev/ttyS0 2>&1
cd /opt/basalt
bin/basalt --version
.venv/bin/python -c 'import numpy, yaml, jinja2'
if [[ -f /opt/ds41-image ]]; then
    sha256sum --quiet -c /opt/ds41-runtime.sha256
    systemctl is-enabled ds41.service
    test ! -e /mnt/ds41
    test ! -e /var/log/ds41/events.jsonl
    HOME=/tmp setpriv --reuid=ds41 --regid=ds41 --init-groups --no-new-privs bin/basalt --version
fi
if [[ -f /opt/ds41-image && $(cat /opt/ds41-image) == prod ]]; then
    test ! -x /usr/local/cuda-13.0/bin/nvcc
    test ! -e build
else
    /usr/local/cuda-13.0/bin/nvcc --version
fi
modinfo -F version nvidia
test "$(modinfo -F version nvidia)" = "$(dpkg-query -W -f='${Version}' nvidia-utils-580-server | cut -d- -f1)"
test -z "$(find /home -name authorized_keys -size +0c -print -quit)"
if [[ -f /opt/ds41-image ]]; then
    python3 /opt/ds41/stream.py --help
else
    # A v1 image receives the probe through metadata, as on a serving boot.
    probe=$(mktemp)
    trap 'unlink "$probe"' EXIT
    curl -fsS --retry 4 -H 'Metadata-Flavor: Google' -o "$probe" \
        http://metadata.google.internal/computeMetadata/v1/instance/attributes/ds41-stream
    python3 "$probe" --help
fi
echo "DS41 SMOKE PASSED"
