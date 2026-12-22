#!/bin/bash
# One-shot public import on Debian 12. Never put tokens in VM metadata.
set -euo pipefail
exec > >(tee -a /var/log/ds41-import.log /dev/ttyS0) 2>&1
work=$(mktemp -d)
BUCKET=$(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/ds41-bucket)
export BUCKET
curl --fail --silent --show-error --retry 4 -H 'Metadata-Flavor: Google' \
    http://metadata.google.internal/computeMetadata/v1/instance/attributes/ds41-relay -o "$work/relay.py"
python3 -c 'import requests'
python3 -u "$work/relay.py" 01 &
first=$!
python3 -u "$work/relay.py" 02 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
if ((status)); then
    echo "DS41 IMPORT FAILED"
    exit 1
fi
echo "DS41 IMPORT COMPLETE"
shutdown -h now
