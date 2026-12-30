#!/usr/bin/env python3
"""Tests of scripts/board_check.py: a fake root directory for the files and a fake function for the one ioctl.
Standard library only; runs anywhere: python3 tests/board_check.py"""
import atexit
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import board_check as bc    # noqa: E402

FEAT = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp"


def cpuinfo(features=FEAT, parts=(0xd05,) * 4 + (0xd0b,) * 4):
    return "".join("processor\t: %d\nFeatures\t: %s\nCPU implementer\t: 0x41\nCPU part\t: 0x%03x\n\n" % (i, features, p)
                   for i, p in enumerate(parts))


class Root:
    """A fake root directory."""

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="board_check_")
        atexit.register(shutil.rmtree, self.dir, True)
        self.denied = set()             # paths (inside the board) without rights
        self.drm = {}                   # node path -> (name, major, minor, patch)
        self.opened = []                # what the fake ioctl function was asked to open

    def put(self, path, text=""):
        full = os.path.join(self.dir, path.lstrip("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as f:
            f.write(text)

    def link(self, path, target):
        full = os.path.join(self.dir, path.lstrip("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        os.symlink(target, full)

    def base(self, kernel="6.1.118", mem_gb=32, compatible="radxa,rock-5b\0rockchip,rk3588\0"):
        self.put("/proc/device-tree/compatible", compatible)
        self.put("/proc/sys/kernel/osrelease", kernel + "\n")
        self.put("/proc/cpuinfo", cpuinfo())
        total = mem_gb * 1024 * 1024 - 300000
        self.put("/proc/meminfo", "MemTotal: %d kB\nMemFree: 1 kB\nMemAvailable: %d kB\n" % (total, total - 900000))
        self.put("/proc/self/status", "Name:\tx\nCpus_allowed_list:\t0-7\n")
        for i, kind in enumerate(("soc-thermal", "bigcore0-thermal", "npu-thermal")):
            self.put("/sys/class/thermal/thermal_zone%d/temp" % i, "%d\n" % (41000 + 1000 * i))
            self.put("/sys/class/thermal/thermal_zone%d/type" % i, kind + "\n")
        self.put("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor", "performance\n")
        return self

    def kbase(self, version="g25p0-00eac0 (UK version 1.31)"):
        self.put("/dev/mali0")
        self.put("/sys/module/bifrost_kbase/version", version + "\n")
        self.put("/sys/class/misc/mali0/device/gpuinfo", "Mali-G610 4 cores r0p0 0x0A080607\n")
        self.put("/lib/firmware/mali_csffw.bin", "x")
        return self

    def rknpu(self, version=(0, 9, 8), node="renderD129"):
        self.put("/dev/dri/" + node)
        self.link("/sys/class/drm/%s/device/driver" % node, "../../../bus/platform/drivers/RKNPU")
        self.drm["/dev/dri/" + node] = ("rknpu",) + tuple(version)
        self.put("/dev/dma_heap/system")
        return self

    def check(self, as_json=False):
        def fake_ioctl(path, request, arg):
            inside = "/" + os.path.relpath(path, self.dir)
            self.opened.append(inside)
            if request != bc.DRM_IOCTL_VERSION or inside not in self.drm:
                raise OSError(25, "ENOTTY")
            name, major, minor, patch = self.drm[inside]
            return struct.pack("<iii", major, minor, patch) + arg[12:64] + name.encode() + b"\0"

        def fake_access(path):
            return ("/" + os.path.relpath(path, self.dir)) not in self.denied

        saved = bc.device_ioctl, bc.access, bc.page_size
        bc.device_ioctl, bc.access, bc.page_size = fake_ioctl, fake_access, lambda: 4096
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                status = bc.main(["--root", self.dir] + (["--json"] if as_json else []))
        finally:
            bc.device_ioctl, bc.access, bc.page_size = saved
        return status, out.getvalue()


def line(text, subject):
    return next(l for l in text.splitlines() if l.split()[1] == subject + ":")


class BoardCheck(unittest.TestCase):
    def test_our_board(self):
        r = Root().base().kbase().rknpu()
        r.put("/dev/dri/renderD128")            # another driver's node: never opened
        status, text = r.check()
        self.assertEqual(status, 0, text)
        self.assertTrue(line(text, "gpu").startswith("ok"), text)
        self.assertIn("UK version 1.31", line(text, "gpu"))
        self.assertIn("rknpu 0.9.8", line(text, "npu"))
        self.assertTrue(line(text, "run").endswith("--npu --gpu-direct"), text)
        self.assertEqual(r.opened, ["/dev/dri/renderD129"])     # the GPU node and renderD128 were not opened
        self.assertNotIn("options:", text)
        self.assertNotIn("kernel:", text)

    def test_architecture(self):
        r = Root().base().kbase().rknpu()
        for info, expected in (("Mali-G610 4 cores r0p0 0xA867", 0), ("Mali-G610 4 cores r0p0 0x0A070607", 1),
                               ("Mali-G610 0 cores r0p0 0x0A080607", 1), ("Mali-G610", 1), ("", 1)):
            r.put("/sys/class/misc/mali0/device/gpuinfo", info)
            self.assertEqual(r.check()[0], expected, info)

    def test_kbase_version_and_firmware(self):
        r = Root().base().kbase().rknpu()
        path = "/lib/firmware/g25p0-00eac0.mali_csffw.bin"
        r.put(path)
        self.assertEqual(json.loads(r.check(True)[1])["gpu"]["firmware"], path)
        for ver in ("g25p0 (UK version 1.31bad)", "g25p0 (UK version 2.0)"):
            r.put("/sys/module/bifrost_kbase/version", ver)
            self.assertEqual(r.check()[0], 1, ver)

    def test_json(self):
        status, text = Root().base().kbase().rknpu().check(as_json=True)
        facts = json.loads(text)
        self.assertEqual((status, facts["status"]), (0, 0))
        self.assertEqual(facts["use"], {"cpu": True, "gpu": True, "npu": True})
        self.assertEqual(facts["npu"]["version"], [0, 9, 8])
        self.assertEqual(facts["gpu"]["uk"], [1, 31])
        self.assertEqual(facts["cpu"]["a76"], 4)

    def test_5_10_older_kbase(self):
        r = Root().base(kernel="5.10.160").kbase("g18p0-01eac0 (UK version 1.18)").rknpu((0, 9, 2), "renderD128")
        status, text = r.check()
        self.assertEqual(status, 1, text)
        self.assertTrue(line(text, "gpu").startswith("no"), text)
        self.assertIn("1.25 or later", line(text, "gpu"))
        self.assertIn("6.1.84", line(text, "kernel"))
        self.assertIn("5.10.160", line(text, "kernel"))
        self.assertIn("older than 0.9.6", line(text, "npu"))
        self.assertIn("--gpu-direct", line(text, "options"))
        self.assertIn("--npu", line(text, "options"))
        self.assertEqual(line(text, "run").split(":", 1)[1].strip(), "build/asm-llm-arm64 -m <model.asmbin>")

    def test_mainline_panthor_rocket(self):
        r = Root().base(kernel="6.18.2")
        r.put("/dev/dri/renderD128")
        r.link("/sys/class/drm/renderD128/device/driver", "../../../bus/platform/drivers/panthor")
        r.put("/dev/accel/accel0")
        r.link("/sys/class/accel/accel0/device/driver", "../../../bus/platform/drivers/rocket")
        status, text = r.check()
        self.assertEqual(status, 1, text)
        self.assertIn("panthor", line(text, "gpu"))
        self.assertIn("rocket", line(text, "npu"))
        self.assertEqual(r.opened, [])          # panthor's node is not opened: its open() makes a context

    def test_no_npu_driver(self):
        status, text = Root().base().kbase().check()
        self.assertEqual(status, 1, text)
        self.assertTrue(line(text, "gpu").startswith("ok"), text)
        self.assertIn("no device of the driver \"rknpu\"", line(text, "npu"))
        self.assertTrue(line(text, "run").endswith("<model.asmbin> --gpu-direct"), text)

    def test_no_rights(self):
        r = Root().base().kbase().rknpu()
        r.denied = {"/dev/mali0", "/dev/dri/renderD129"}
        status, text = r.check()
        self.assertEqual(status, 1, text)
        self.assertIn("may not use it", line(text, "gpu"))
        self.assertIn("may not use it", line(text, "npu"))
        self.assertRegex(line(text, "npu"), "add this user to the group|udev rule")
        self.assertEqual(r.opened, [])

    def test_no_rights_on_the_heap_only(self):
        r = Root().base().kbase().rknpu()
        r.denied = {"/dev/dma_heap/system"}
        status, text = r.check()
        self.assertEqual(status, 0, text)
        self.assertIn("may start more slowly", line(text, "npu"))

    def test_8_gb(self):
        status, text = Root().base(mem_gb=8).kbase().rknpu().check()
        self.assertEqual(status, 0, text)
        self.assertTrue(line(text, "memory").startswith("warn"), text)
        self.assertIn("--npu-mem", line(text, "memory"))

    def test_not_an_rk3588(self):
        r = Root().base(compatible="raspberrypi,5-model-b\0brcm,bcm2712\0")
        r.put("/proc/cpuinfo", cpuinfo(parts=(0xd0b,) * 4))
        r.put("/dev/dri/renderD128")
        status, text = r.check()
        self.assertEqual(status, 1, text)
        self.assertIn("not an RK3588", line(text, "board"))
        self.assertEqual(r.opened, [])

    def test_no_sdot(self):
        r = Root().base()
        r.put("/proc/cpuinfo", cpuinfo(features="fp asimd evtstrm crc32", parts=(0xd03,) * 4))
        status, text = r.check()
        self.assertEqual(status, 2, text)
        self.assertIn("asimddp", line(text, "processor"))

    def test_partial_information(self):
        r = Root().base().kbase().rknpu()
        r.put("/proc/meminfo", "MemTotal: 1024000 kB")
        for i in range(3):
            r.put("/sys/class/thermal/thermal_zone%d/temp" % i, "0")
        r.put("/sys/class/thermal/thermal_zone16/temp", "40000")
        status, text = r.check()
        self.assertEqual(status, 0)
        self.assertIn("skips", line(text, "memory"))
        self.assertIn("--rest", line(text, "options"))
        self.assertNotIn("--cool", line(text, "options"))
        r.put("/proc/cpuinfo", cpuinfo().replace("cpuid", "", 1))
        self.assertEqual(r.check()[0], 2)

    def test_unknown_accel(self):
        r = Root().base()
        r.put("/dev/accel/accel0")
        self.assertNotIn("rocket", line(r.check()[1], "npu"))

    def test_16k_pages_and_no_sensors(self):
        r = Root().base().kbase().rknpu()
        for i in range(3):
            os.remove(os.path.join(r.dir, "sys/class/thermal/thermal_zone%d/temp" % i))
        saved = bc.page_size
        status, text = r.check()        # the fake page size is 4096 here
        self.assertIn("--rest", line(text, "options"))
        self.assertEqual(status, 0)
        b = bc.Board(r.dir)
        bc.page_size = lambda: 16384
        try:
            bc.device_ioctl, keep = (lambda *a: (_ for _ in ()).throw(OSError(25, "x"))), bc.device_ioctl
            self.assertEqual(b.run(), 1)
        finally:
            bc.page_size, bc.device_ioctl = saved, keep
        self.assertTrue(any(s == "pages" and l == "no" for l, s, _ in b.lines))


if __name__ == "__main__":
    unittest.main()
