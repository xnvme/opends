#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Run nixlbench once: OP between GPU memory and a file in DIR through the NIXL
# plugin BACKEND, at block sizes from 64 KiB to 16 MiB. nixlbench makes the
# file and checks the data at every block size; a mismatch fails the run.
set -e

if [ $# -ne 4 ]; then
	echo "usage: nixlbench.sh PREFIX BACKEND OP DIR" >&2
	echo "  PREFIX holds NIXL and nixlbench, OP is READ or WRITE" >&2
	exit 1
fi

PREFIX=$1
BACKEND=$2
OP=$3
DIR=$4

export NIXL_PLUGIN_DIR="$PREFIX/lib/plugins"
export LD_LIBRARY_PATH="$PREFIX/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# An idle GPU lowers its PCIe link speed, and DMA from a drive does not count as work
gpu_link() {
	echo "gpu_link_$1=$(nvidia-smi --query-gpu=pstate,pcie.link.gen.current,pcie.link.gen.max --format=csv,noheader | head -1)"
}

# nixlbench checks a read against the fill of a file it made in the same run
rm -f "$DIR"/nixlbench_*_test_file_*

gpu_link before
"$PREFIX/bin/nixlbench" --backend "$BACKEND" --op_type "$OP" --filepath "$DIR" \
	--initiator_seg_type VRAM --storage_enable_direct --check_consistency \
	--total_buffer_size $((2 << 30)) \
	--start_block_size $((64 << 10)) --max_block_size $((16 << 20)) \
	--start_batch_size 8 --max_batch_size 8 --pipeline_depth 4
gpu_link after
