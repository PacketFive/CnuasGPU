#!/usr/bin/env bash
#
# Run the CnuasGPU device-dependent smoke tests inside a throwaway VM.
#
# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
#
# compute_smoke and sgemm_smoke go through libcnuasrt's device-pointer
# layer, so they need a real /dev/cnuasgpu0, which means the CnuasGPU PCIe
# device, which means a guest. Everything else in lib/test runs on the
# host; these two cannot, and that is why they were the last part of
# Phase 6.1 to be verified.
#
# Rather than maintain a distro image, this boots the *host's own kernel*
# with a purpose-built initramfs. The driver is then guaranteed to load,
# because it was compiled against the very kernel that is booting: no
# module signing, no vermagic mismatch, no guest package management. The
# initramfs holds busybox, cnuasgpu.ko, the two libraries and the two test
# binaries, and an init that insmods, runs them, reports and powers off.
#
# The exit status is the guest's: 0 only if both smokes passed inside the
# VM. Nothing is left running and nothing is installed on the host.
#
# Usage:
#   ./run-smoke-vm.sh              # build what is needed, run, report
#   ./run-smoke-vm.sh --keep       # keep the workdir for inspection
#   ./run-smoke-vm.sh --gpus 2     # more than one device, for multi_gpu_smoke

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CNUASGPU="$(cd "${HERE}/.." && pwd)"
REPO="$(cd "${CNUASGPU}/../.." && pwd)"

QEMU="${QEMU:-${REPO}/qemu/build/qemu-system-x86_64}"
KVER="$(uname -r)"
KERNEL="${KERNEL:-/boot/vmlinuz-${KVER}}"
GPUS=1
KEEP=0

while [ $# -gt 0 ]; do
    case "$1" in
        --keep) KEEP=1 ;;
        --gpus) shift; GPUS="${1:-1}" ;;
        --gpus=*) GPUS="${1#*=}" ;;
        -h|--help) sed -n '3,27p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

die() { echo "error: $*" >&2; exit 1; }

[ -x "${QEMU}" ] || die "no qemu at ${QEMU}; build it with: ninja -C qemu/build qemu-system-x86_64"
command -v busybox >/dev/null || die "busybox is required to build the initramfs"
command -v cpio >/dev/null || die "cpio is required to build the initramfs"

# Distributions ship /boot/vmlinuz mode 0600 root:root, so an unprivileged
# run cannot hand it to QEMU. Nothing here needs root beyond reading that
# one file, so copy it out once into a cache the user owns rather than
# running the whole script elevated.
KCACHE="${XDG_CACHE_HOME:-${HOME}/.cache}/cnuas"
if [ ! -r "${KERNEL}" ]; then
    if [ -e "${KERNEL}" ] && sudo -n true 2>/dev/null; then
        mkdir -p "${KCACHE}"
        cached="${KCACHE}/$(basename "${KERNEL}")"
        if [ ! -r "${cached}" ]; then
            echo "==> ${KERNEL} is not readable; caching a copy in ${cached}"
            sudo cat "${KERNEL}" > "${cached}"
        fi
        KERNEL="${cached}"
    else
        die "cannot read ${KERNEL}; set KERNEL= to a readable bzImage"
    fi
fi

# The module has to match the kernel we are about to boot, so build it
# against that kernel's headers rather than trusting whatever is on disk.
echo "==> building driver against ${KVER}"
make -s -C "${CNUASGPU}/driver" KDIR="/lib/modules/${KVER}/build" >/dev/null
[ -f "${CNUASGPU}/driver/cnuasgpu.ko" ] || die "driver build produced no cnuasgpu.ko"

echo "==> building libraries and tests"
make -s -C "${CNUASGPU}/lib" >/dev/null

WORK="$(mktemp -d /tmp/cnuasgpu-smoke-vm.XXXXXX)"
cleanup() { [ "${KEEP}" = 1 ] || rm -rf "${WORK}"; }
trap cleanup EXIT

ROOT="${WORK}/root"
mkdir -p "${ROOT}"/{bin,sbin,proc,sys,dev,opt}

# busybox supplies every userspace utility the init needs. Linking the
# applets by hand keeps the image to one real binary.
cp "$(command -v busybox)" "${ROOT}/bin/busybox"
for applet in sh mount umount insmod ls cat echo sleep poweroff dmesg mkdir; do
    ln -sf busybox "${ROOT}/bin/${applet}"
done

cp "${CNUASGPU}/driver/cnuasgpu.ko" "${ROOT}/opt/"
for t in compute_smoke sgemm_smoke cnuasrt_smoke multi_gpu_smoke; do
    cp "${CNUASGPU}/lib/test/${t}" "${ROOT}/opt/"
done

# The test binaries are dynamically linked, so the loader and every
# dependency have to come along. Asking ldd is more durable than a list,
# but it has to be asked in the build tree: the binaries carry an $ORIGIN
# rpath to ../libcnuasrt, and from inside the initramfs that resolves to
# nothing, so ldd on the copies silently reports the Cnuas libraries as
# "not found" and never mentions what they in turn pull in (libgomp).
copy_libs() {
    local bin="$1" lib
    while read -r lib; do
        [ -f "${lib}" ] || continue
        mkdir -p "${ROOT}$(dirname "${lib}")"
        cp -n "${lib}" "${ROOT}${lib}" 2>/dev/null || true
    done < <(ldd "${bin}" 2>/dev/null | grep -o '/[^ ]*\.so[^ ]*')
}
for t in compute_smoke sgemm_smoke cnuasrt_smoke multi_gpu_smoke; do
    copy_libs "${CNUASGPU}/lib/test/${t}"
done
copy_libs "${CNUASGPU}/lib/libcnuasrt/libcnuasrt.so.0.2.0"
copy_libs "${CNUASGPU}/lib/libcnuasdev/libcnuasdev.so.0.1.0"
copy_libs "$(command -v busybox)"

# The backends have to be harvested in their own right. Since 6.1c they
# are not linked into anything, so nothing else in this list mentions
# them, and only they pull in libgomp: miss this and the guest quietly
# finds scalar alone and runs two orders of magnitude slower while still
# reporting PASS.
for so in "${CNUASGPU}/lib/compute/"libcnuasrt-*.so; do copy_libs "${so}"; done

# The Cnuas libraries are picked up from /opt via LD_LIBRARY_PATH rather
# than the rpath baked in by the build tree, which does not exist here.
cp "${CNUASGPU}/lib/libcnuasdev/libcnuasdev.so.0."* "${ROOT}/opt/"
cp "${CNUASGPU}/lib/libcnuasrt/libcnuasrt.so.0.2.0" "${ROOT}/opt/"
( cd "${ROOT}/opt" && ln -sf libcnuasrt.so.0.2.0 libcnuasrt.so.0 \
                   && ln -sf libcnuasdev.so.0.1.0 libcnuasdev.so.0 )

# Since Phase 6.1c libcnuasrt.so contains no compute code at all: it
# dlopen()s a backend at first use. Shipping it without them gives a guest
# that loads the driver, opens the device and then cannot add two numbers.
# /opt/cnuas is the "<dir of the library>/cnuas" entry in the loader's
# search path, which is the layout `make install` produces.
mkdir -p "${ROOT}/opt/cnuas"
cp "${CNUASGPU}/lib/compute/"libcnuasrt-*.so "${ROOT}/opt/cnuas/"

# A distinctive marker is more reliable than QEMU's exit status: the
# guest kernel can panic after the tests have already reported.
cat > "${ROOT}/init" <<'INIT'
#!/bin/sh
export PATH=/bin:/sbin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev 2>/dev/null

echo "==> insmod cnuasgpu.ko"
if ! insmod /opt/cnuasgpu.ko; then
    echo "CNUASGPU-SMOKE-RESULT: insmod-failed"
    poweroff -f
fi

echo "==> devices:"
ls -l /dev/cnuasgpu* 2>&1

export LD_LIBRARY_PATH=/opt
echo "==> compute backends visible to the loader:"
CNUAS_COMPUTE_LIST=1 /opt/compute_smoke 2>&1

rc=0
for t in compute_smoke sgemm_smoke; do
    echo "==> ${t}"
    if /opt/${t}; then
        echo "--- ${t}: PASS"
    else
        echo "--- ${t}: FAIL"
        rc=1
    fi
done

echo "CNUASGPU-SMOKE-RESULT: ${rc}"
poweroff -f
INIT
chmod +x "${ROOT}/init"

echo "==> packing initramfs"
( cd "${ROOT}" && find . | cpio -o -H newc --quiet | gzip -9 ) > "${WORK}/initramfs.gz"

devices=()
for i in $(seq 0 $((GPUS - 1))); do
    devices+=(-device "cnuasgpu,gpu_id=$((i + 1))")
done

# KVM with -cpu host is not just faster: it passes AVX2/AVX-512 through, so
# the compute loader inside the guest selects the same backend it would on
# the host. Under plain TCG the default CPU model advertises neither and
# every smoke silently runs scalar, which still passes but measures
# nothing. Fall back to -cpu max, which at least advertises AVX2 to TCG.
accel=(-machine q35)
if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
    accel=(-machine q35,accel=kvm -cpu host)
else
    accel=(-machine q35 -cpu max)
    echo "==> /dev/kvm not usable, falling back to TCG (slow)"
fi

echo "==> booting guest (${GPUS} device(s))"
LOG="${WORK}/console.log"
set +e
"${QEMU}" \
    "${accel[@]}" -m 2G -smp 2 \
    -kernel "${KERNEL}" \
    -initrd "${WORK}/initramfs.gz" \
    -append "console=ttyS0 panic=1" \
    "${devices[@]}" \
    -nographic -no-reboot 2>&1 | tee "${LOG}"
set -e

echo
# The guest writes to a serial console, so every line arrives CR-terminated;
# matching without stripping that compares against a string that never equals
# the expected one.
result="$(tr -d '\r' < "${LOG}" | grep -o 'CNUASGPU-SMOKE-RESULT: .*' | tail -n 1 || true)"
if [ -z "${result}" ]; then
    echo "FAILED: guest never reported a result"
    KEEP=1; echo "console log kept at ${LOG}"
    exit 1
fi
if [ "${result}" != "CNUASGPU-SMOKE-RESULT: 0" ]; then
    echo "FAILED: ${result}"
    KEEP=1; echo "console log kept at ${LOG}"
    exit 1
fi
echo "OK: compute_smoke and sgemm_smoke passed against a real /dev/cnuasgpu0"
