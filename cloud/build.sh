#!/bin/bash
# One-shot startup script for an empty Ubuntu 24.04 GCE builder.
set -Eeuo pipefail
umask 022
exec > >(tee -a /var/log/ds41-build.log /dev/ttyS0) 2>&1
trap 'echo "DS41 BUILD FAILED line $LINENO" > /dev/ttyS0' ERR
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
export PATH=/usr/local/cuda-13.0/bin:$PATH
export UV_PYTHON=/usr/bin/python3 UV_PYTHON_DOWNLOADS=never
apt_install() { apt-get -o DPkg::Lock::Timeout=300 -o Acquire::Retries=4 install -y --no-install-recommends "$@"; }
echo "DS41 build start $(date -u)"
# A digest selects the versioned pair. Keep the original v1 recipe available.
attributes=http://metadata.google.internal/computeMetadata/v1/instance/attributes
bucket=$(curl -fsS -H 'Metadata-Flavor: Google' "$attributes/ds41-bucket")
[[ "$bucket" =~ ^[a-z0-9][a-z0-9._-]+[a-z0-9]$ ]]
digest=$(curl -fsS -H 'Metadata-Flavor: Google' "$attributes/ds41-build-digest" 2>/dev/null || true)
if [[ -n "$digest" ]]; then
    [[ "$digest" =~ ^[0-9a-f]{64}$ ]]
fi
packages() { dpkg-query -W -f='${db:Status-Abbrev} ${binary:Package}\n' | awk '$1=="ii" {print $2}' | LC_ALL=C sort; }
cd /var/tmp
apt-get -o Acquire::Retries=4 update
apt_install python3-requests libcurl4t64 libavcodec60 libavformat60 libavutil58 libswscale7 nvme-cli mdadm numactl sysstat jq
# Ubuntu supplies open NVIDIA modules built against its exact GCP kernel ABI.
apt_install linux-modules-nvidia-580-server-open-gcp nvidia-utils-580-server libnvidia-compute-580-server
curl -fsSL --retry 4 -o cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
echo 'd2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba  cuda-keyring.deb' | sha256sum -c
dpkg -i cuda-keyring.deb
apt-get -o Acquire::Retries=4 update
apt_install libcublas-13-0 cuda-cudart-13-0
packages > runtime-packages
apt_install "linux-headers-$(uname -r)" linux-headers-gcp build-essential cmake ninja-build ccache git python3-venv fio cuda-toolkit-13-0
if [[ -n "$digest" ]]; then apt_install libcurl4-openssl-dev; fi
LC_ALL=C comm -13 runtime-packages <(packages) > /opt/ds41-dev-packages
printf '%s\n' 'export PATH=/usr/local/cuda-13.0/bin:$PATH' > /etc/profile.d/ds41.sh
kernel=$(uname -r)
modinfo -k "$kernel" -F version nvidia
test "$(modinfo -k "$kernel" -F version nvidia)" = "$(dpkg-query -W -f='${Version}' nvidia-utils-580-server | cut -d- -f1)"
nvcc --version
echo "DS41 tools installed $(date -u)"
mkdir -p /opt/basalt
if [[ -n "$digest" ]]; then
    file="$digest.tar.gz"
    dest=/opt
else
    file=ds41-source-v1.tar.gz
    dest=/opt/basalt
fi
curl -fsS --retry 4 -H "Authorization: Bearer $(curl -fsS -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token | jq -er .access_token)" -o source.tar.gz "https://storage.googleapis.com/$bucket/build/$file"
echo "${digest:-9d26d5e1a95848d95451dab3d3ced6f6cb67eabc318f7710d3abeefd0018ea36}  source.tar.gz" | sha256sum -c
tar xzf source.tar.gz -C "$dest"
unlink source.tar.gz
cd /opt/basalt
fmx=OFF
if [[ -f /opt/ds41/fmx-image ]]; then fmx=ON; fi
cmake -S . -B build -DBASALT_FMX1="$fmx" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DBASALT_MODELS=deepseek41
cmake --build build -j 8
if [[ -n "$digest" ]]; then
    bash /opt/ds41/ds41_download/build
    echo "$digest" > /opt/ds41/source.sha256
    exec bash /opt/ds41/finalize dev
fi
bin/basalt --version
.venv/bin/python -c 'import numpy, yaml, jinja2'
/usr/bin/python3 -c 'import requests'
dpkg-query -W > /opt/ds41-packages.tsv
apt-get clean
cloud-init clean --logs --machine-id
echo "DS41 BUILD COMPLETE $(date -u)"
echo "DS41 BUILD COMPLETE" > /dev/ttyS0
sync
shutdown -h now
