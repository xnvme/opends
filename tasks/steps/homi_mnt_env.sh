#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Run a command with the mount of each drive in the drive's variable:
# OPENDS_HOMI_MNT for the first of MOUNT[,MOUNT...] and OPENDS_HOMI_MNT_<n>
# for the others.
set -e

if [ $# -lt 2 ]; then
	echo "usage: homi_mnt_env.sh MOUNT[,MOUNT...] COMMAND [ARG...]" >&2
	exit 1
fi

IFS=, read -r -a MOUNTS <<< "$1"
shift
export OPENDS_HOMI_MNT=${MOUNTS[0]}
for i in "${!MOUNTS[@]}"; do
	[ "$i" = 0 ] || export "OPENDS_HOMI_MNT_$i=${MOUNTS[$i]}"
done
exec "$@"
