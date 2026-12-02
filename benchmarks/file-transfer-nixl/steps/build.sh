#!/bin/bash
# SPDX-License-Identifier: BSD-3-Clause
# Clone NIXL at REF and build it and nixlbench with the GDS plugin and the
# OPENDS plugin, the OPENDS plugin against the OpenDS in OPENDS_PREFIX. Both
# are installed into BUILD_DIR/prefix.
set -e

if [ $# -ne 5 ]; then
	echo "usage: build.sh REMOTE REF SRC_DIR BUILD_DIR OPENDS_PREFIX" >&2
	echo "  SRC_DIR and BUILD_DIR are deleted and made afresh" >&2
	exit 1
fi

REMOTE=$1
REF=$2
SRC_DIR=$3
BUILD_DIR=$4
OPENDS_PREFIX=$5
PREFIX=$BUILD_DIR/prefix

export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_HOME=/usr/local/cuda

rm -rf "$SRC_DIR" "$BUILD_DIR"
git init -q "$SRC_DIR"
cd "$SRC_DIR"
git fetch -q --depth 1 "$REMOTE" "$REF"
git checkout -q --detach FETCH_HEAD

meson setup "$BUILD_DIR/nixl" "$SRC_DIR" --prefix "$PREFIX" --libdir lib \
	-Dbuildtype=release -Denable_plugins=GDS,OPENDS \
	-Dbuild_tests=false -Dbuild_examples=false \
	-Dopends_path="$OPENDS_PREFIX" -Dopends_lib=opends_aisio
meson install -C "$BUILD_DIR/nixl"

# NIXL leaves a plugin out when it does not find what the plugin links
for plugin in GDS OPENDS; do
	if [ ! -f "$PREFIX/lib/plugins/libplugin_$plugin.so" ]; then
		echo "error: NIXL built no $plugin plugin" >&2
		exit 1
	fi
done

meson setup "$BUILD_DIR/nixlbench" "$SRC_DIR/benchmark/nixlbench" \
	--prefix "$PREFIX" --libdir lib -Dbuildtype=release -Dnixl_path="$PREFIX"
meson install -C "$BUILD_DIR/nixlbench"
