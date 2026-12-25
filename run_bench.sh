#!/bin/sh
# Build the Metal transformer benchmark, run it, then run the PyTorch
# reference on the same machine.
#
# Run from the project root on an aarch64 Linux host (or an ARM Linux VM on a
# Mac). If the Metal compiler is the x86-64 Linux build, set QEMU to the
# x86-64 user-mode emulator path, for example:
#   QEMU="$HOME/qemu/root/usr/bin/qemu-x86_64-static" sh run_bench.sh
set -eu
METAL="${METAL:-metal-cross}"
QEMU="${QEMU:-}"
TARGET="${TARGET:-aarch64}"
PYTHON="${PYTHON:-python3}"
"$QEMU" "$METAL" build goosenn.metl --io --opt --no-solver --target "$TARGET" -o /tmp/metal_bench
/tmp/metal_bench
"$PYTHON" transformer_bench.py
