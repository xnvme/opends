#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Build uPCIe's dmabuf_import module at a given commit and load it in place of
# the one the guest image has. Run this script in the guest before the stack
# comes up.
set -e

if [ $# -ne 3 ]; then
	echo "usage: rocm_dmabuf_import.sh REMOTE REF SRC_DIR" >&2
	echo "  REF is a branch, tag, or commit hash; SRC_DIR is deleted and made afresh" >&2
	exit 1
fi

REMOTE=$1
REF=$2
SRC_DIR=$3
MODULE_DIR=$SRC_DIR/experimental/dmabuf_import/module

rm -rf "$SRC_DIR"
git clone "$REMOTE" "$SRC_DIR"
cd "$SRC_DIR"
# A pinned commit may sit on no branch. Fetch it by hash.
if ! git rev-parse --verify --quiet "origin/$REF^{commit}" > /dev/null &&
   ! git rev-parse --verify --quiet "$REF^{commit}" > /dev/null; then
	git fetch origin "$REF"
fi
# origin/REF for a branch. A tag or a commit hash is REF itself.
if git rev-parse --verify --quiet "origin/$REF^{commit}" > /dev/null; then
	git checkout --detach "origin/$REF"
else
	git checkout --detach "$REF"
fi

make -C "$MODULE_DIR"
# insmod fails when the image's module could not be removed
modprobe -r dmabuf_import || true
insmod "$MODULE_DIR/dmabuf_import.ko"
echo "dmabuf_import of $REMOTE at $(git rev-parse --short HEAD) loaded"
