#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Tear down the HOMI/qublk stack and return the NVMe device to the driver
# homi_stack_up.sh found it on. clear_homi_stack.sh stops the stack; this
# rebinds nvme after it, unless the drive was with userspace before. BDF may
# be a comma-separated list, as for homi_stack_up.sh.
set -e

# A second argument is accepted and ignored, for callers that pass the mount:
# clear_homi_stack.sh unmounts whatever is on a ublk device.
if [ $# -lt 1 ] || [ $# -gt 2 ]; then
	echo "usage: homi_stack_down.sh BDF[,BDF...]" >&2
	exit 1
fi

IFS=, read -r -a BDFS <<< "$1"
if [ ${#BDFS[@]} -eq 0 ]; then
	echo "error: no drive to give back" >&2
	exit 1
fi
HERE=$(dirname "$0")

"$HERE/clear_homi_stack.sh"

for BDF in "${BDFS[@]}"; do
	# Without a record no stack took the drive from nvme here, and it is left
	# where it is: a rebind of a drive that this machine keeps on vfio-pci
	# would take it away.
	if [ "$(cat "/run/homi/nvme_driver.$BDF" 2>/dev/null)" = nvme ]; then
		# Rebind nvme; recover with a PCI remove+rescan if a wedged userspace
		# owner left the controller in a bad state.
		for _ in 1 2 3; do
			if "$HERE/rebind_nvme.sh" "$BDF"; then
				# only now: after a rebind that failed, the next call tries again
				rm -f "/run/homi/nvme_driver.$BDF"
				break
			fi
			echo 1 > "/sys/bus/pci/devices/$BDF/remove" 2>/dev/null || true
			echo 1 > /sys/bus/pci/rescan 2>/dev/null || true
			sleep 1
		done
	else
		rm -f "/run/homi/nvme_driver.$BDF"
	fi
	echo "HOMI stack down: $BDF on $(basename "$(readlink "/sys/bus/pci/devices/$BDF/driver" 2>/dev/null)")"
done

rm -f /run/homi/ublk_dev
