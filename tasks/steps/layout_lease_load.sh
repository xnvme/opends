#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Build the layout_lease module of the xal checkout against the running kernel
# and load it. OPENDS_AISIO_LAYOUT_LEASE=1 takes its leases through it.
set -e

if [ $# -ne 1 ]; then
	echo "usage: layout_lease_load.sh XAL_SRC_DIR" >&2
	exit 1
fi

MOD_DIR=$1/experimental/layout_lease/module

# Without the option XFS breaks a layout lease at a reflink only.
if ! grep -qx 'CONFIG_EXPORTFS_BLOCK_OPS=y' "/boot/config-$(uname -r)"; then
	echo "error: the kernel was built without CONFIG_EXPORTFS_BLOCK_OPS" >&2
	exit 1
fi

if [ -e /sys/module/layout_lease ]; then
	rmmod layout_lease
fi
make -C "$MOD_DIR" clean
make -C "$MOD_DIR"
insmod "$MOD_DIR/layout_lease.ko"
test -c /dev/layout_lease
