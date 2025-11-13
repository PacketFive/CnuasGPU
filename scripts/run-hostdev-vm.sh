#!/usr/bin/env bash
#
# Run the CnuasGPU host character-device tests inside a throwaway VM.
#
# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
#
# lib/test/cnuasgpu_host_device_smoke needs a loaded cnuasgpu_host.ko and
# a /dev/cnuasgpu_hostN. Loading a module needs root, and on a Secure
# Boot machine it needs a signed one, so the test cannot simply be run on
# a developer's host. This script boots a kernel with a purpose-built
# initramfs instead: nothing is installed, nothing is left running, and
# the module is compiled against the very kernel that boots, so there is
# no vermagic mismatch and no signing requirement.
#
# Unlike run-smoke-vm.sh there is no emulated PCI device here and no
# CnuasGPU QEMU fork is needed: the whole point of the host character
# device is that it needs no PCI function. Any qemu-system-x86_64 will
# do.
#
# The guest runs the test once per feature configuration, because the
# capability toggles are module parameters and a running device cannot
# change them:
#
#   default          every feature on
#   async=N          batched submission refused, everything else works
#   zerocopy=N       mmap refused, copies still work
#   pinned=N         pinned allocation and dma-buf export refused
#   devices=3        more than one node
#   invalid          four parameter combinations that must refuse to load
#
# The exit status is the guest's: 0 only if every configuration passed.
#
# Usage:
#   ./run-hostdev-vm.sh                  # build what is needed, run, report
#   ./run-hostdev-vm.sh --keep           # keep the workdir for inspection
#   KERNEL=/path/to/bzImage ./run-hostdev-vm.sh
#   KDIR=/path/to/kbuild ./run-hostdev-vm.sh
#
# KERNEL and KDIR must describe the same kernel. By default both come
# from the running one.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CNUASGPU="$(cd "${HERE}/.." && pwd)"

QEMU="${QEMU:-$(command -v qemu-system-x86_64 || true)}"
KVER="$(uname -r)"
KERNEL="${KERNEL:-/boot/vmlinuz-${KVER}}"
KDIR="${KDIR:-/lib/modules/${KVER}/build}"
KEEP=0

while [ $# -gt 0 ]; do
    case "$1" in
        --keep) KEEP=1 ;;
        -h|--help) sed -n '3,36p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

die() { echo "error: $*" >&2; exit 1; }

[ -n "${QEMU}" ] && [ -x "${QEMU}" ] || die "no qemu-system-x86_64 found; set QEMU="
command -v busybox >/dev/null || die "busybox is required to build the initramfs"
command -v cpio >/dev/null || die "cpio is required to build the initramfs"
[ -d "${KDIR}" ] || die "no kernel build tree at ${KDIR}; set KDIR="

# Distributions ship /boot/vmlinuz mode 0600 root:root, so an
# unprivileged run cannot hand it to QEMU. Nothing here needs root beyond
# reading that one file, so copy it out once into a cache the user owns
# rather than running the whole script elevated.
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

# The workdir lives in the build tree rather than /tmp so that a run
# leaves its artefacts next to everything else the build produced, and so
# that --keep points somewhere durable.
WORK="${CNUASGPU}/out/hostdev-vm"
rm -rf "${WORK}"
mkdir -p "${WORK}"
cleanup() { [ "${KEEP}" = 1 ] || rm -rf "${WORK}"; }
trap cleanup EXIT

# The module has to match the kernel that is about to boot, so build it
# against that kernel's headers rather than trusting whatever is on disk.
echo "==> building cnuasgpu_host.ko against ${KDIR}"
MODBUILD="${WORK}/modbuild"
mkdir -p "${MODBUILD}"
cp "${CNUASGPU}/driver/cnuasgpu_host.c" \
   "${CNUASGPU}/driver/cnuasgpu_host.h" \
   "${CNUASGPU}/driver/cnuasgpu.h" "${MODBUILD}/"
printf 'obj-m += cnuasgpu_host.o\n' > "${MODBUILD}/Makefile"
make -s -C "${KDIR}" M="${MODBUILD}" modules >/dev/null
[ -f "${MODBUILD}/cnuasgpu_host.ko" ] || die "no cnuasgpu_host.ko was produced"

echo "==> building the gated test"
make -s -C "${CNUASGPU}/lib/test" cnuasgpu_host_device_smoke >/dev/null

ROOT="${WORK}/root"
mkdir -p "${ROOT}"/{bin,sbin,proc,sys,dev,opt}

cp "$(command -v busybox)" "${ROOT}/bin/busybox"
for applet in sh mount umount insmod rmmod ls cat echo sleep poweroff dmesg \
              mkdir grep test printf; do
    ln -sf busybox "${ROOT}/bin/${applet}"
done

cp "${MODBUILD}/cnuasgpu_host.ko" "${ROOT}/opt/"
cp "${CNUASGPU}/lib/test/cnuasgpu_host_device_smoke" "${ROOT}/opt/"

# The test is dynamically linked, so the loader and every dependency have
# to come along.
while read -r lib; do
    [ -f "${lib}" ] || continue
    mkdir -p "${ROOT}$(dirname "${lib}")"
    cp -n "${lib}" "${ROOT}${lib}" 2>/dev/null || true
done < <(ldd "${CNUASGPU}/lib/test/cnuasgpu_host_device_smoke" 2>/dev/null \
         | grep -o '/[^ ]*\.so[^ ]*')

# A distinctive marker is more reliable than QEMU's exit status: the
# guest kernel can panic after the tests have already reported.
cat > "${ROOT}/init" <<'INIT'
#!/bin/sh
export PATH=/bin:/sbin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev 2>/dev/null

rc=0

# devnode_mode is relaxed only inside this throwaway guest. The module
# defaults to 0600 because the arena is one shared address space, and
# nothing here argues that 0666 is a sensible deployment.
run_case() {
    name="$1"; shift
    echo "==> ${name}: insmod cnuasgpu_host.ko $*"
    if ! insmod /opt/cnuasgpu_host.ko devnode_mode=0666 "$@"; then
        echo "--- ${name}: INSMOD-FAILED"
        rc=1
        return
    fi
    ls -l /dev/cnuasgpu_host* 2>&1
    if /opt/cnuasgpu_host_device_smoke; then
        echo "--- ${name}: PASS"
    else
        echo "--- ${name}: FAIL"
        rc=1
    fi
    if ! rmmod cnuasgpu_host; then
        echo "--- ${name}: RMMOD-FAILED"
        rc=1
    fi
    if [ -e /dev/cnuasgpu_host0 ]; then
        echo "--- ${name}: NODE-SURVIVED-RMMOD"
        rc=1
    fi
}

# A parameter combination the module documents as invalid has to be
# refused at load rather than clamped into something that works.
run_reject() {
    name="$1"; shift
    echo "==> ${name}: expecting insmod to refuse: $*"
    if insmod /opt/cnuasgpu_host.ko "$@" 2>/dev/null; then
        echo "--- ${name}: ACCEPTED-BAD-PARAMS"
        rmmod cnuasgpu_host
        rc=1
    else
        echo "--- ${name}: correctly refused"
    fi
}

# A larger arena than the other cases need, because the concurrency
# cases allocate and free repeatedly and the bump allocator never reuses
# an offset.
run_case default        devmem_mb=256 pinned_max_mb=8 queue_depth=16 batch_max=8
run_case async-off      devmem_mb=64 pinned_max_mb=4 async=N
run_case zerocopy-off   devmem_mb=64 pinned_max_mb=4 zerocopy=N
run_case pinned-off     devmem_mb=64 pinned=N
run_case dmabuf-off     devmem_mb=64 pinned_max_mb=4 dmabuf=N
run_case minimal        devmem_mb=1 pinned_max_mb=1 queue_depth=1 batch_max=1

echo "==> multi-node"
if insmod /opt/cnuasgpu_host.ko devnode_mode=0666 devices=3 devmem_mb=64 pinned_max_mb=8; then
    n=0
    for d in /dev/cnuasgpu_host0 /dev/cnuasgpu_host1 /dev/cnuasgpu_host2; do
        [ -e "$d" ] && n=$((n+1))
    done
    if [ "$n" = 3 ]; then
        echo "--- multi-node: 3 nodes present"
    else
        echo "--- multi-node: FAIL, ${n} node(s)"
        rc=1
    fi
    if CNUASGPU_HOST_DEVICE=/dev/cnuasgpu_host2 /opt/cnuasgpu_host_device_smoke; then
        echo "--- multi-node: PASS on the third node"
    else
        echo "--- multi-node: FAIL on the third node"
        rc=1
    fi
    rmmod cnuasgpu_host || rc=1
else
    echo "--- multi-node: INSMOD-FAILED"
    rc=1
fi

run_reject devmem-zero   devmem_mb=0
run_reject devmem-huge   devmem_mb=100000
run_reject pinned-above  devmem_mb=8 pinned_max_mb=16
run_reject qdepth-zero   queue_depth=0
run_reject batch-huge    batch_max=99999
run_reject devices-many  devices=99
run_reject mode-bad      devnode_mode=010000

echo "==> kernel messages from the module:"
dmesg | grep cnuasgpu_host

if dmesg | grep -q -e 'BUG:' -e 'WARNING:' -e 'general protection' -e 'use-after-free'; then
    echo "--- kernel reported a fault"
    dmesg | grep -e 'BUG:' -e 'WARNING:' -e 'general protection' -e 'use-after-free'
    rc=1
fi

echo "CNUASGPU-HOSTDEV-RESULT: ${rc}"
poweroff -f
INIT
chmod +x "${ROOT}/init"

echo "==> packing initramfs"
( cd "${ROOT}" && find . | cpio -o -H newc --quiet | gzip -9 ) > "${WORK}/initramfs.gz"

accel=(-machine q35 -cpu max)
if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
    accel=(-machine q35,accel=kvm -cpu host)
else
    echo "==> /dev/kvm not usable, falling back to TCG (slow)"
fi

echo "==> booting guest"
LOG="${WORK}/console.log"
set +e
"${QEMU}" \
    "${accel[@]}" -m 2G -smp 2 \
    -kernel "${KERNEL}" \
    -initrd "${WORK}/initramfs.gz" \
    -append "console=ttyS0 panic=1 loglevel=7" \
    -nographic -no-reboot \
    -serial "file:${LOG}" \
    -display none >/dev/null 2>&1
set -e

echo "==> guest output"
sed -n '/==> default/,$p' "${LOG}" 2>/dev/null || cat "${LOG}"

result="$(grep -o 'CNUASGPU-HOSTDEV-RESULT: [0-9]*' "${LOG}" | tail -1 | awk '{print $2}')"
if [ -z "${result}" ]; then
    echo "==> the guest never reported a result; full log at ${LOG}"
    KEEP=1
    exit 1
fi

if [ "${result}" = 0 ]; then
    echo "==> all host character-device configurations passed"
else
    echo "==> at least one configuration failed; full log at ${LOG}"
    KEEP=1
fi
exit "${result}"
