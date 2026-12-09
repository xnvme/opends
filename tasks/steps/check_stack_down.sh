#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Fail unless the stack is down: no HOMI process running, no ublk device
# mounted, and the NVMe controller free. Free is on the kernel driver, or on
# vfio-pci or uio_pci_generic with no process that has the drive open, as on a
# machine that keeps its drives with userspace. Run it before installing or
# claiming anything, so a run on a shared machine stops instead of replacing
# the libraries and daemons someone else is using. BDF may be a
# comma-separated list of drives.
set -u

if [ $# -ne 1 ]; then
	echo "usage: check_stack_down.sh BDF[,BDF...]" >&2
	exit 1
fi

IFS=, read -r -a BDFS <<< "$1"
if [ ${#BDFS[@]} -eq 0 ]; then
	echo "error: no drive to check" >&2
	exit 1
fi
busy=0

for name in homid xnvme-homi xnvme-qublk; do
	if pids=$(pgrep -d, -x "$name"); then
		echo "error: $name is running (pid $pids)" >&2
		busy=1
	fi
done

mnts=$(findmnt -rno TARGET,SOURCE 2>/dev/null | awk '$2 ~ /\/dev\/ublkb/ { print $1 }')
if [ -n "$mnts" ]; then
	echo "error: mounted over ublk: $mnts" >&2
	busy=1
fi

state=""
for BDF in "${BDFS[@]}"; do
	dev=/sys/bus/pci/devices/$BDF
	driver=$(basename "$(readlink "$dev/driver" 2>/dev/null)")
	case "$driver" in
		nvme) ;;
		vfio-pci | uio_pci_generic)
			# what a server, another program or a guest holds the drive through
			nodes=("$dev"/resource[0-9]*)
			if [ -e "$dev/iommu_group" ]; then
				group=$(basename "$(readlink "$dev/iommu_group")")
				nodes+=("/dev/vfio/$group" "/dev/vfio/noiommu-$group")
			fi
			for n in "$dev"/vfio-dev/vfio*; do
				[ ! -e "$n" ] || nodes+=("/dev/vfio/devices/${n##*/}")
			done
			for n in "$dev"/uio/uio*; do
				[ ! -e "$n" ] || nodes+=("/dev/${n##*/}")
			done
			pids=$(for n in "${nodes[@]}"; do
				real=$(readlink -f "$n")
				# empty where the node's directory is not there, and it would match all
				[ -n "$real" ] || continue
				find /proc/[0-9]*/fd -lname "$real" 2>/dev/null
				grep -l -F -- "$real" /proc/[0-9]*/maps 2>/dev/null
			done | cut -d/ -f3 | sort -u | tr '\n' ' ')
			if [ -n "$pids" ]; then
				echo "error: $BDF is on $driver and in use (pid $pids)" >&2
				busy=1
			fi
			;;
		*)
			echo "error: $BDF is bound to '${driver:-nothing}', not nvme, vfio-pci or uio_pci_generic" >&2
			busy=1
			;;
	esac
	state="$state $BDF on $driver"
done

if [ "$busy" -ne 0 ]; then
	echo "error: the stack is up on $(hostname); bring it down and run again" >&2
	exit 1
fi
echo "stack down on $(hostname):$state"
