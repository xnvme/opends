#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Bring up the upstream HOMI/qublk stack so the aisio backend can join it and
# read files on a mounted filesystem. Hands the NVMe controller to userspace
# (xnvme homi serve), exposes it as a ublk block device (qublk) and mounts the
# existing XFS over it at MOUNT. The same XFS is what the ref/cufile phases
# mounted via the kernel driver, so any file written there (e.g. the sync-read
# pattern) is still present after the remount.
set -e

if [ $# -ne 2 ]; then
	echo "usage: homi_stack_up.sh BDF MOUNT" >&2
	exit 1
fi

BDF=$1
MOUNT=$2
HERE=$(dirname "$0")
HOMI_ID=1

die() {
	echo "error: $1" >&2
	cat "$2" >&2 || true
	exit 1
}

mkdir -p /run/homi

# Clear any stale stack from a crashed or aborted prior run before bringing up
# a fresh one.
"$HERE/clear_homi_stack.sh"

# The driver homi_stack_down.sh gives the drive back to. A record that is
# there stays: after a run that never came down, the drive is not where it began.
[ -e "/run/homi/nvme_driver.$BDF" ] ||
	basename "$(readlink "/sys/bus/pci/devices/$BDF/driver" 2>/dev/null)" > "/run/homi/nvme_driver.$BDF"

# Hand the controller to userspace (unmounts the kernel mount, unbinds nvme,
# leaves the controller in a clean power-on state).
"$HERE/unbind_nvme.sh" "$BDF" "$MOUNT"

# Diagnostic: let the daemons dump a core on crash (paired with a file
# core_pattern). Harmless when cores are disabled by policy.
ulimit -c unlimited 2>/dev/null || true

# The server's host heap is the pool every secondary draws from; the aisio
# driver alone asks for 256 MiB by default.
echo "starting homi"
setsid xnvme homi serve "$BDF" --homi-id "$HOMI_ID" --be upcie \
	--host-heap-size $((512 * 1024 * 1024)) \
	< /dev/null > /run/homi/homi.log 2>&1 &
# 'xnvme homi status' exits non-zero until the server is up and its devices ready.
for _ in $(seq 1 120); do
	xnvme homi status --homi-id "$HOMI_ID" > /dev/null 2>&1 && break
	if ! pgrep -x xnvme-homi > /dev/null; then
		die "homi exited during startup" /run/homi/homi.log
	fi
	sleep 0.5
done
if ! xnvme homi status --homi-id "$HOMI_ID" > /dev/null 2>&1; then
	die "homi did not become ready" /run/homi/homi.log
fi

echo "starting qublk"
setsid xnvme qublk serve "$BDF" --be upcie --homi-id "$HOMI_ID" --nqueues 1 \
	< /dev/null > /run/homi/qublk.log 2>&1 &
UBLK=""
for _ in $(seq 1 60); do
	UBLK=$(grep -oE '/dev/ublkb[0-9]+' /run/homi/qublk.log 2>/dev/null | head -1)
	[ -n "$UBLK" ] && [ -b "$UBLK" ] && break
	sleep 0.3
done
if [ -z "$UBLK" ] || [ ! -b "$UBLK" ]; then
	die "qublk did not expose a ublk device" /run/homi/qublk.log
fi
echo "$UBLK" > /run/homi/ublk_dev

mkdir -p "$MOUNT"
mount "$UBLK" "$MOUNT"

echo "HOMI stack up: homi + qublk ($UBLK) mounted at $MOUNT"
