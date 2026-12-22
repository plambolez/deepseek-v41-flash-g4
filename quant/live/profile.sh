#!/bin/bash
# Optional Linux software samples during only our own public-fixture decode.
# Uses perf on this guest's single server PID. Leaves system settings alone.
set -euo pipefail
umask 077
tag=$1
[[ $tag =~ ^(aligned|diag|oracle)[0-9]+$ ]]
dir=/mnt/ds41/$tag
for ((i=0;i<1800;i++)); do
    if [[ -f $dir/timing.csv ]] && [[ $(grep -c '^D,' "$dir/timing.csv") -ge 160 ]]; then break; fi
    sleep 0.25
done
[[ $(grep -c '^D,' "$dir/timing.csv") -ge 160 ]]
pid=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
[[ $pid =~ ^[0-9]+$ ]]
[[ $(stat -c %u "/proc/$pid") == "$(id -u)" ]]
[[ $(readlink "/proc/$pid/exe") == /opt/basalt/bin/basalt ]]
tr '\0' '\n' < "/proc/$pid/environ" | grep -Fxq "MX_TIMING=$dir/timing.csv"
cd "$dir"
test ! -e perf.data
cat "/proc/$pid/status" > decode.status
ps -T -p "$pid" -o tid,psr,pcpu,comm > decode.threads
sudo -n perf record --clockid mono -e cpu-clock:u -F 149 -p "$pid" -o - -- sleep 3 > perf.data
perf report --stdio --sort symbol,dso --percent-limit 0.05 -i - < perf.data > profile.txt
perf script --ns -F time,tid,ip,sym,dso -i - < perf.data > samples.txt
head -35 profile.txt
wc -l samples.txt
