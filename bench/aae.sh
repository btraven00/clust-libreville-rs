#!/bin/bash
# AAE harness (fixed during the session), from the repository root: bench/aae.sh OUT.log
# The scan workload on scpipe's micro-cluster graphs (bench/graphs/scpipe_*.npz, git-ignored).
set -uo pipefail
cargo build --release --example scan 2>&1 | tail -1
target/release/examples/scan bench/graphs/scpipe_zheng.npz bench/graphs/scpipe_hlca.npz bench/graphs/scpipe_aifi.npz --workers 8 --repeat 5 > $1 2>&1
/usr/bin/time -f "peak_gb: %M" target/release/examples/scan bench/graphs/scpipe_aifi.npz --workers 8 --repeat 1 2>&1 >/dev/null | awk '/peak_gb/ {printf "peak_gb: %.3f\n", $2/1e6}' >> $1
cat $1
