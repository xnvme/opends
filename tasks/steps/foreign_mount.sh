#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Run a command with OPENDS_HOMI_MNT at an XFS file system on a loop device,
# which is on no drive the homi group holds. Fail unless the driver refused
# the mount for that reason.
set -u

if [ $# -lt 1 ]; then
	echo "usage: foreign_mount.sh COMMAND [ARG...]" >&2
	exit 1
fi

img=$(mktemp) || exit 1
mnt=$(mktemp -d) || exit 1
log=$(mktemp) || exit 1
cleanup() {
	umount "$mnt" 2>/dev/null
	rmdir "$mnt"
	rm -f "$img" "$log"
}
trap cleanup EXIT

truncate -s 512M "$img" || exit 1
mkfs.xfs -q "$img" || exit 1
mount -o loop "$img" "$mnt" || exit 1

OPENDS_HOMI_MNT="$mnt" "$@" 2> "$log"
rc=$?
cat "$log" >&2
if ! grep -q "is not the one on" "$log"; then
	echo "error: the mount check did not refuse $mnt" >&2
	exit 1
fi
exit $rc
