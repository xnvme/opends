#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Bring up a single-host NVMe-oF loop so the aisio backend can read a mounted
# filesystem over fabrics without a homi stack: a Soft-RoCE link on NETDEV, a
# kernel nvmet target exporting BLOCKDEV over RDMA, a kernel nvme-rdma
# connection to that target, and the existing XFS on it mounted at MOUNT from
# that connection, which is where the driver maps a file under its lease. The
# last two lines printed are the settings that reach the same target through
# xNVMe's rdma backend, as a second controller on the subsystem.
set -e

if [ $# -ne 3 ]; then
	echo "usage: fabrics_loop_up.sh NETDEV BLOCKDEV MOUNT" >&2
	exit 1
fi

NETDEV=$1
BLOCKDEV=$2
MOUNT=$3
HERE=$(dirname "$0")
NQN=nqn.2014-08.org.nvmexpress:uuid:3f9d2e6c-0c5b-4b1e-9b7a-6d2f1c8a4e10
PORT=4420
CFG=/sys/kernel/config/nvmet

die() {
	echo "error: $1" >&2
	exit 1
}

"$HERE/fabrics_loop_down.sh" "$MOUNT"

if findmnt -rn -S "$BLOCKDEV" > /dev/null; then
	die "$BLOCKDEV is mounted; unmount it before exporting it"
fi
if [ "$(blkid -o value -s TYPE "$BLOCKDEV" 2>/dev/null)" != "xfs" ]; then
	die "no xfs filesystem on $BLOCKDEV"
fi

ADDR=$(ip -4 -o addr show dev "$NETDEV" | awk '{print $4}' | cut -d/ -f1 | head -1)
[ -n "$ADDR" ] || die "$NETDEV has no IPv4 address"

# A host whose RDMA core is not the in-tree one (Mellanox OFED) has to load an
# rxe built against it beforehand; modprobe then has nothing to add.
if ! lsmod | grep -q "^rdma_rxe "; then
	modprobe rdma_rxe
fi
if ! rdma link show 2>/dev/null | grep -q "netdev $NETDEV"; then
	rdma link add "rxe_$NETDEV" type rxe netdev "$NETDEV"
fi
modprobe nvmet
modprobe nvmet_rdma
modprobe nvme_rdma

mkdir -p "$CFG/subsystems/$NQN"
echo 1 > "$CFG/subsystems/$NQN/attr_allow_any_host"
mkdir -p "$CFG/subsystems/$NQN/namespaces/1"
echo "$BLOCKDEV" > "$CFG/subsystems/$NQN/namespaces/1/device_path"
echo 1 > "$CFG/subsystems/$NQN/namespaces/1/enable"
mkdir -p "$CFG/ports/1"
echo rdma > "$CFG/ports/1/addr_trtype"
echo ipv4 > "$CFG/ports/1/addr_adrfam"
echo "$ADDR" > "$CFG/ports/1/addr_traddr"
echo "$PORT" > "$CFG/ports/1/addr_trsvcid"
ln -sf "$CFG/subsystems/$NQN" "$CFG/ports/1/subsystems/$NQN"

nvme connect -t rdma -a "$ADDR" -s "$PORT" -n "$NQN"

# The connection's namespace shows up under the subsystem NQN once udev has
# settled.
NS=""
for _ in $(seq 1 50); do
	for blk in /sys/block/nvme*; do
		[ -e "$blk/device/subsysnqn" ] || continue
		if [ "$(cat "$blk/device/subsysnqn")" = "$NQN" ]; then
			NS="/dev/$(basename "$blk")"
		fi
	done
	[ -n "$NS" ] && [ -b "$NS" ] && break
	sleep 0.2
done
[ -n "$NS" ] && [ -b "$NS" ] || die "no namespace appeared for $NQN"

mkdir -p "$MOUNT"
mount "$NS" "$MOUNT"

echo "fabrics loop up: $BLOCKDEV as $NQN on rdma $ADDR:$PORT, $NS mounted at $MOUNT"
# nvmet takes a queue of 128 entries over RDMA by default, and the depth is a
# power of two below it.
echo "OPENDS_AISIO_QUEUE_DEPTH=64"
echo "OPENDS_AISIO_FABRICS=$ADDR:$PORT/$NQN"
