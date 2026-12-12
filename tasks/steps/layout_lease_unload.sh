#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Unload the layout_lease module. It stays while a process has its device open.
set -e

if [ -e /sys/module/layout_lease ]; then
	rmmod layout_lease
fi
