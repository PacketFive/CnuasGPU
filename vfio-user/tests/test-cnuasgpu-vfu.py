#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
"""
Functional test for cnuasgpu-vfu.

Starts the server, attaches it to QEMU through vfio-user-pci under the qtest
accelerator, and drives the device from the qtest protocol. A SEQPACKET
listener stands in for the CnuasLink switch.

Usage: test-cnuasgpu-vfu.py SERVER QEMU
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

VENDOR, DEVICE = 0x1b36, 0x0018
SLOT = 4
BAR0 = 0xfe000000
BAR2 = 0x800000000
DEVMEM = 8 << 30
GPU_ID, SM_COUNT = 3, 8

VENDOR_ID, DEVICE_ID, REVISION, FW_VERSION = 0x000, 0x004, 0x008, 0x00c
GPU_ID_REG, SM_COUNT_REG, LANES_PER_SM, TENSOR_SIZE = 0x010, 0x014, 0x018, 0x01c
DEVMEM_LO, DEVMEM_HI = 0x020, 0x024
IRQ_STATUS, IRQ_MASK = 0x100, 0x104
LINK_STATUS = 0x200
TX_OFF_LO, TX_OFF_HI, TX_LEN, TX_DOORBELL = 0x204, 0x208, 0x20c, 0x210
RX_OFF_LO, RX_OFF_HI, RX_BUF_SIZE, RX_LEN, RX_CONSUME = (
    0x214, 0x218, 0x21c, 0x220, 0x224)
IRQ_TX_DONE, IRQ_RX_AVAIL = 1, 2
LINK_UP, LINK_RX_READY = 1, 2

TX_OFF = 0x1000
RX_OFF = 0x20000


class QTest:
    def __init__(self, path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.bind(path)
        self.sock.listen(1)
        self.buf = b""

    def accept(self):
        self.sock.settimeout(30)
        self.conn, _ = self.sock.accept()
        self.conn.settimeout(30)

    def cmd(self, line):
        self.conn.sendall(line.encode() + b"\n")
        while True:
            while b"\n" not in self.buf:
                self.buf += self.conn.recv(1 << 20)
            resp, self.buf = self.buf.split(b"\n", 1)
            resp = resp.decode()
            if resp.startswith("IRQ"):
                continue
            if not resp.startswith("OK"):
                raise RuntimeError(f"qtest '{line}': {resp}")
            return resp[3:]

    def cfg_addr(self, reg):
        return 0x80000000 | SLOT << 11 | (reg & 0xfc)

    def cfg_read(self, reg, size=4):
        self.cmd(f"outl 0xcf8 {self.cfg_addr(reg):#x}")
        off = 0xcfc + (reg & 3)
        op = {1: "inb", 2: "inw", 4: "inl"}[size]
        return int(self.cmd(f"{op} {off:#x}"), 16)

    def cfg_write(self, reg, val, size=4):
        self.cmd(f"outl 0xcf8 {self.cfg_addr(reg):#x}")
        off = 0xcfc + (reg & 3)
        op = {1: "outb", 2: "outw", 4: "outl"}[size]
        self.cmd(f"{op} {off:#x} {val:#x}")

    def readl(self, off):
        return int(self.cmd(f"readl {BAR0 + off:#x}"), 16)

    def writel(self, off, val):
        self.cmd(f"writel {BAR0 + off:#x} {val:#x}")

    def devmem_write(self, off, data):
        self.cmd(f"write {BAR2 + off:#x} {len(data):#x} 0x{data.hex()}")

    def devmem_read(self, off, size):
        return bytes.fromhex(self.cmd(f"read {BAR2 + off:#x} {size:#x}")[2:])

    def enable(self):
        self.cfg_write(0x10, BAR0)
        self.cfg_write(0x18, BAR2 & 0xffffffff)
        self.cfg_write(0x1c, BAR2 >> 32)
        self.cfg_write(0x04, 0x0006, 2)


def check(cond, what):
    if not cond:
        raise AssertionError(what)
    print(f"ok - {what}")


def wait_for(fn, what, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            print(f"ok - {what}")
            return
        time.sleep(0.05)
    raise AssertionError(what)


def find_cap(qt, cap_id):
    pos = qt.cfg_read(0x34, 1)
    while pos:
        if qt.cfg_read(pos, 1) == cap_id:
            return pos
        pos = qt.cfg_read(pos + 1, 1)
    return 0


def main():
    server_bin, qemu_bin = sys.argv[1], sys.argv[2]
    tmp = tempfile.mkdtemp(prefix="cnuasgpu-vfu-")
    vfu_path = os.path.join(tmp, "vfu.sock")
    link_path = os.path.join(tmp, "link.sock")
    qt_path = os.path.join(tmp, "qtest.sock")
    procs = []

    for size in ("24M", "2T"):
        bad = subprocess.run([server_bin, "-d", size, vfu_path],
                             stderr=subprocess.DEVNULL)
        check(bad.returncode != 0, f"device memory size {size} rejected")

    link = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    link.bind(link_path)
    link.listen(1)
    link.settimeout(10)

    try:
        server = subprocess.Popen([server_bin, "-l", link_path,
                                   "-d", "8G", "-i", str(GPU_ID),
                                   "--sm-count", str(SM_COUNT), vfu_path])
        procs.append(server)
        port, _ = link.accept()
        port.settimeout(5)
        check(True, "server connected to CnuasLink")
        wait_for(lambda: os.path.exists(vfu_path), "vfio-user socket created")

        qt = QTest(qt_path)
        qemu = subprocess.Popen([
            qemu_bin, "-machine", "pc,accel=qtest,memory-backend=mem",
            "-object", "memory-backend-memfd,id=mem,size=64M,share=on",
            "-m", "64M", "-display", "none", "-nodefaults",
            "-qtest", f"unix:{qt_path}", "-qtest-log", "/dev/null",
            "-device", '{"driver":"vfio-user-pci","addr":"%d",'
                       '"socket":{"path":"%s","type":"unix"}}'
                       % (SLOT, vfu_path)])
        procs.append(qemu)
        qt.accept()

        check(qt.cfg_read(0x00) == DEVICE << 16 | VENDOR,
              "vendor/device ID 1b36:0018")
        check(qt.cfg_read(0x2c) == 0x1100 << 16 | 0x1af4,
              "subsystem ID 1af4:1100")
        check(qt.cfg_read(0x08) == 0x0b400001,
              "class 0x0b40 (co-processor), revision 1")
        check(qt.cfg_read(0x3d, 1) == 1, "interrupt pin A")
        check(find_cap(qt, 0x05) != 0, "MSI capability present")
        px = find_cap(qt, 0x10)
        check(px != 0, "PCIe capability present")
        check(qt.cfg_read(px + 0x12, 2) & 0x3ff == 5 | 16 << 4,
              "PCIe link status Gen5 x16")

        qt.cfg_write(0x10, 0xffffffff)
        check(qt.cfg_read(0x10) & ~0xf == 0xffff0000, "BAR0 is 64 KiB")
        qt.cfg_write(0x14, 0xffffffff)
        check(qt.cfg_read(0x14) == 0, "BAR1 not implemented")
        qt.cfg_write(0x18, 0xffffffff)
        qt.cfg_write(0x1c, 0xffffffff)
        bar2 = qt.cfg_read(0x1c) << 32 | qt.cfg_read(0x18)
        check(bar2 & 0xf == 0xc, "BAR2 is 64-bit prefetchable memory")
        check(bar2 & ~0xf == (1 << 64) - DEVMEM,
              "BAR2 size matches --devmem-size")
        qt.enable()

        check(qt.readl(VENDOR_ID) == VENDOR and qt.readl(DEVICE_ID) == DEVICE,
              "ID registers")
        check(qt.readl(REVISION) == 1 and qt.readl(FW_VERSION) == 0x00010000,
              "revision and firmware version")
        check(qt.readl(GPU_ID_REG) == GPU_ID, "GPU_ID matches --gpu-id")
        check(qt.readl(SM_COUNT_REG) == SM_COUNT and
              qt.readl(LANES_PER_SM) == 32 and qt.readl(TENSOR_SIZE) == 16,
              "geometry registers")
        check(qt.readl(DEVMEM_LO) == DEVMEM & 0xffffffff and
              qt.readl(DEVMEM_HI) == DEVMEM >> 32,
              "DEVMEM_SIZE matches BAR2")
        check(qt.readl(LINK_STATUS) == LINK_UP, "link up")

        pattern = bytes(range(256)) * 16
        qt.devmem_write(DEVMEM - len(pattern), pattern)
        check(qt.devmem_read(DEVMEM - len(pattern), len(pattern)) == pattern,
              "device memory read back at the top of BAR2")

        qt.writel(IRQ_STATUS, 0xffffffff)
        check(qt.readl(IRQ_STATUS) == 0, "IRQ status write-1-to-clear")

        frame = bytes(reversed(range(256))) * 8
        qt.devmem_write(TX_OFF, frame)
        qt.writel(TX_OFF_LO, TX_OFF)
        qt.writel(TX_OFF_HI, 0)
        qt.writel(TX_LEN, len(frame))
        qt.writel(TX_DOORBELL, 1)
        check(port.recv(1 << 17) == frame,
              "TX frame taken from device memory reached the link")
        check(qt.readl(IRQ_STATUS) & IRQ_TX_DONE, "TX done interrupt")

        qt.writel(IRQ_STATUS, IRQ_TX_DONE)
        qt.writel(TX_OFF_LO, (DEVMEM - 16) & 0xffffffff)
        qt.writel(TX_OFF_HI, (DEVMEM - 16) >> 32)
        qt.writel(TX_LEN, 32)
        qt.writel(TX_DOORBELL, 1)
        time.sleep(0.2)
        check(qt.readl(IRQ_STATUS) & IRQ_TX_DONE == 0,
              "TX past the end of device memory rejected")

        qt.writel(RX_OFF_LO, RX_OFF)
        qt.writel(RX_OFF_HI, 0)
        qt.writel(RX_BUF_SIZE, 4096)
        rx = bytes(range(200)) * 10
        port.send(rx)
        wait_for(lambda: qt.readl(LINK_STATUS) & LINK_RX_READY,
                 "RX frame delivered")
        check(qt.readl(RX_LEN) == len(rx), "RX length")
        check(qt.devmem_read(RX_OFF, len(rx)) == rx,
              "RX data in device memory")
        check(qt.readl(IRQ_STATUS) & IRQ_RX_AVAIL, "RX available interrupt")

        port.send(b"x" * 100)
        time.sleep(0.3)
        check(qt.readl(RX_LEN) == len(rx), "second frame waits for consume")
        qt.writel(RX_CONSUME, 1)
        wait_for(lambda: qt.readl(RX_LEN) == 100,
                 "queued frame delivered after consume")
        qt.writel(RX_CONSUME, 1)

        port.send(b"y" * 5000)
        port.send(b"z" * 64)
        wait_for(lambda: qt.readl(RX_LEN) == 64,
                 "frame larger than the guest buffer dropped")
        qt.writel(RX_CONSUME, 1)

        qt.writel(IRQ_MASK, 3)
        qt.cmd("outb 0xcf9 0x6")
        qt.enable()
        wait_for(lambda: qt.readl(IRQ_MASK) == 0 and
                 qt.readl(RX_BUF_SIZE) == 0, "registers cleared on reset")
        check(qt.readl(LINK_STATUS) == LINK_UP, "link kept across reset")
        check(qt.devmem_read(TX_OFF, len(frame)) == frame,
              "device memory kept across reset")

        link.close()
        port.close()
        wait_for(lambda: qt.readl(LINK_STATUS) == 0,
                 "link down after the peer closes")
        qt.writel(IRQ_STATUS, 0xffffffff)
        qt.writel(TX_OFF_LO, TX_OFF)
        qt.writel(TX_OFF_HI, 0)
        qt.writel(TX_LEN, 64)
        qt.writel(TX_DOORBELL, 1)
        time.sleep(0.2)
        check(qt.readl(IRQ_STATUS) == 0, "TX doorbell ignored while link down")
    finally:
        for p in reversed(procs):
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")


if __name__ == "__main__":
    main()
