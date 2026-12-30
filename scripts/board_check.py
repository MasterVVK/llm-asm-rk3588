#!/usr/bin/env python3
"""board_check.py - what the engine can use on this board, and why not.

It changes nothing and starts no work on the GPU or the NPU. What it asks, and who answers
(file:line in armbian/linux-rockchip rk-6.1-rkr6.1 @ 82c6b3ef unless said otherwise):

  files      /proc/cpuinfo, /proc/meminfo, /proc/sys/..., /sys/class/thermal/*, /sys/devices/system/cpu/*,
             /proc/device-tree/compatible: plain reads.
  GPU        /dev/mali0 is checked with stat() and access(), never opened: kbase_open (mali_kbase_core_linux.c:687) calls
             kbase_device_firmware_init_once (:706 in FriendlyELEC g25p0), which loads the firmware and boots the GPU's MCU on the first
             open after boot. The kbase release and UK version come from /sys/module/bifrost_kbase/version
             (MODULE_VERSION, mali_kbase_core_linux.c:6080; shown by the kernel's module version attribute), the
             product from /sys/class/misc/mali0/device/gpuinfo (gpuinfo_show, mali_kbase_core_linux.c:3089).
  NPU        a render node is opened only when its sysfs driver link ends in RKNPU. The one
             request is DRM_IOCTL_VERSION. The script requests no NPU job, allocation or mapping.
             The driver controls power on open and close.
  dma heap   /dev/dma_heap/system is checked with stat() and access() only.

Exit status (estimates, without trying inference): 0 all three pass these checks;
1 only the CPU or the CPU and one accelerator pass; 2 the CPU could not be confirmed.
Python 3.9+, standard library only.
"""
import argparse
import errno
import json
import os
import re
import stat
import struct
import sys

DRM_IOCTL_VERSION = 0xC0406400          # _IOWR('d', 0, struct drm_version), 64 bytes (npu.s)
UK_NEED = (1, 25)                       # gpu.s sets cs_fault_report_enable (UK 1.25) in the 112-byte group create (UK 1.19)
UK_READ = ((1, 30), (1, 31))            # the kbase interfaces whose sources were read for the engine's calls
NPU_DOMAINS = (0, 9, 6)                 # rknpu_mem_create.iommu_domain_id exists (rk-5.10-rkr8: rknpu_ioctl.h)
NPU_MEASURED = (0, 9, 8)
# NEON; SDOT (matmul.s); fp16 arithmetic (attnh.s, fmla .8h); LSE atomics (threads.s, ldadd); CRC32 (tkfile.s, a document's file)
FEATURES_NEED = ("asimd", "asimddp", "fphp", "asimdhp", "atomics", "crc32", "cpuid")  # threads.s reads MIDR_EL1
MIDR_A55, MIDR_A76 = 0xd05, 0xd0b
# Which kernels have the GPU driver the engine needs (kbase g25p0 or g29p1), by the trees read on 2026-12-30
KERNELS = ("Kernels with the newer driver, by their sources as read on 30 December 2026, none of them tried: the board makers' 6.1 kernels from 6.1.84 on (Armbian \"vendor\" rk-6.1-rkr4.1 "
           "and later, Radxa linux-6.1-stan-rkr5.1, Orange Pi orange-pi-6.1-rk35xx, FriendlyELEC nanopi6-v6.1.y, Khadas "
           "khadas-edges-6.1.y) and Rockchip's own develop-5.10 at 5.10.257. With the older one: every other 5.10 kernel seen "
           "(5.10.66 to 5.10.209) and 6.1.43 and 6.1.75")
SPARE_MIB = 1024                        # npu.s NPU_MEM_SPARE


def access(path):
    """Whether this process may read and write path (access(2): a query). Tests replace this function."""
    return os.access(path, os.R_OK | os.W_OK)


def page_size():
    """The kernel's page size (sysconf: a query). Tests replace this function."""
    return os.sysconf("SC_PAGE_SIZE")


def device_ioctl(path, request, arg):
    """Open path read-write, one ioctl, close. -> the bytes the kernel wrote. Tests replace this function."""
    import fcntl
    fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    try:
        buf = bytearray(arg)
        fcntl.ioctl(fd, request, buf, True)
        return bytes(buf)
    finally:
        os.close(fd)


def drm_version(path):
    """DRM_IOCTL_VERSION -> (name, major, minor, patchlevel). The name buffer is ours; the kernel copies into it."""
    import ctypes
    name = ctypes.create_string_buffer(64)
    arg = struct.pack("<iiiiQQQQQQ", 0, 0, 0, 0, 63, ctypes.addressof(name), 0, 0, 0, 0)
    out = device_ioctl(path, DRM_IOCTL_VERSION, arg)
    major, minor, patch = struct.unpack_from("<iii", out, 0)
    got = out[64:].split(b"\0")[0] if len(out) > 64 else name.value     # a fake may append the name
    return got.decode("ascii", "replace"), major, minor, patch


class Board:
    def __init__(self, root="/"):
        self.root = root
        self.lines = []                 # (level, subject, text)
        self.facts = {}

    # --- files -------------------------------------------------------------------------------------------------
    def p(self, path):
        return os.path.join(self.root, path.lstrip("/"))

    def read(self, path, default=None):
        try:
            with open(self.p(path), "rb") as f:
                return f.read().decode("utf-8", "replace")
        except OSError:
            return default

    def ls(self, path):
        try:
            return sorted(os.listdir(self.p(path)))
        except OSError:
            return []

    def say(self, level, subject, text):
        self.lines.append((level, subject, text))

    def rights(self, path):
        """-> None when the node is missing, else (usable, why not). stat() and access() only."""
        try:
            st = os.stat(self.p(path))
        except OSError:
            return None
        if access(self.p(path)):
            return True, ""
        try:
            import grp
            group = grp.getgrgid(st.st_gid).gr_name
        except (ImportError, KeyError):
            group = "gid %d" % st.st_gid
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o060 == 0o060:
            why = ("the device belongs to the group %s (mode %04o): add this user to the group %s (sudo usermod -aG %s "
                   "<user>, then log in again)" % (group, mode, group, group))
        else:
            why = ("access denied (mode %04o, group %s). Check the udev rule, e.g. KERNEL==\"%s\", "
                   "MODE=\"0660\", GROUP=\"render\" in /etc/udev/rules.d, and this user in that group; or run as root"
                   % (mode, group, os.path.basename(path)))
        return False, why

    # --- the checks --------------------------------------------------------------------------------------------
    def soc(self):
        compat = self.read("/proc/device-tree/compatible", "") or self.read("/sys/firmware/devicetree/base/compatible", "")
        names = [c for c in compat.split("\0") if c]
        rk = any(c.startswith("rockchip,rk3588") for c in names)
        self.facts["soc"] = {"compatible": names, "rk3588": rk}
        release = (self.read("/proc/sys/kernel/osrelease", "") or "").strip()
        self.facts["kernel"] = release
        if rk:
            self.say("ok", "board", "an RK3588 board (%s), Linux kernel %s" % (names[0] if names else "?", release or "?"))
        else:
            self.say("no", "board", "not an RK3588 board (%s), Linux kernel %s: the engine can use the graphics and neural "
                     "processors of the RK3588 only; here at most the ordinary processor cores"
                     % (names[0] if names else "no device tree", release or "?"))
        return rk

    def cpu(self):
        text = self.read("/proc/cpuinfo", "")
        feats, parts = None, []
        for block in text.split("\n\n"):
            part = None
            for line in block.splitlines():
                key, _, val = line.partition(":")
                key = key.strip()
                if key == "Features":
                    feats = set(val.split()) if feats is None else feats.intersection(val.split())
                elif key == "CPU part":
                    try:
                        part = int(val.strip(), 16)
                    except ValueError:
                        pass
            if part is not None:
                parts.append(part)
        feats = feats or set()
        missing = [f for f in FEATURES_NEED if f not in feats]
        extra = [f for f in ("i8mm", "bf16", "sve") if f in feats]
        little = sum(1 for x in parts if x == MIDR_A55)
        big = len(parts) - little       # threads.s: every core whose MIDR part is not 0xd05 counts as big
        a76 = sum(1 for x in parts if x == MIDR_A76)
        allowed = self.read("/proc/self/status", "")
        m = re.search(r"Cpus_allowed_list:\s*(\S+)", allowed or "")
        self.facts["cpu"] = {"features_missing": missing, "features_extra": extra, "cores": len(parts), "big": big,
                             "a76": a76, "a55": little, "allowed": m.group(1) if m else None}
        ok = bool(text) and not missing and len(parts) > 0
        if not text:
            self.say("no", "processor", "/proc/cpuinfo cannot be read: what the processor can do is not known")
        elif not parts:
            self.say("no", "processor", "no ARM CPU part was found in /proc/cpuinfo")
        elif missing:
            self.say("no", "processor", "/proc/cpuinfo does not report %s on all cores. Some engine paths may fail" % ", ".join(missing))
        else:
            self.say("ok", "processor", "it has the instructions the engine's code uses (%s)%s" % (", ".join(FEATURES_NEED),
                     "; also %s, which the engine does not use" % ", ".join(extra) if extra else ""))
        if parts:
            self.say("ok" if a76 else "warn", "cores", "%d fast (%d Cortex-A76) and %d slow (Cortex-A55)%s%s" % (
                big, a76, little, "; this process may use CPUs %s" % m.group(1) if m else "",
                "" if a76 else ": no Cortex-A76; the engine takes every core that is not a Cortex-A55 for a fast one"))
        return ok

    def memory(self):
        info = {}
        for line in (self.read("/proc/meminfo", "") or "").splitlines():
            m = re.match(r"(\w+):\s+(\d+)", line)
            if m:
                info[m.group(1)] = int(m.group(2)) // 1024
        total, avail = info.get("MemTotal", 0), info.get("MemAvailable", 0)
        try:
            page = page_size()
        except (ValueError, OSError):
            page = 4096
        self.facts["memory"] = {"total_mib": total, "available_mib": avail, "page_size": page}
        if not total or "MemAvailable" not in info:
            self.say("warn", "memory", "incomplete /proc/meminfo. Without MemAvailable the engine skips its NPU memory check")
        else:
            lvl = "ok" if avail >= 20 * 1024 else "warn"
            self.say(lvl, "memory", "%d MiB, of which %d MiB are available system-wide%s" % (total, avail, "" if lvl == "ok" else
                     ": less than on the 32 GB board the engine was measured on. The engine maps the model file: to run from "
                     "memory and not from the disk, the file has to fit there, smaller than about %d MiB; allow extra for buffers and weights "
                     "(--npu-mem defaults to 2048 MiB of pinned layer weights on Qwen4)"
                     % max(avail - SPARE_MIB, 0)))
        if page == 4096:
            self.say("ok", "pages", "memory pages of 4 KiB, as the engine expects")
        else:
            self.say("no", "pages", "memory pages of %d bytes: the engine's graphics and neural processor code expects "
                     "4 KiB; only the ordinary processor cores can be used, and that was not measured" % page)
        return page == 4096

    def gpu(self):
        g = {"node": "/dev/mali0", "usable": False}
        self.facts["gpu"] = g
        name = "graphics processor (GPU)"
        panthor = [n for n in self.ls("/sys/class/drm") if n.startswith("renderD") and
                   self.driver_of("/sys/class/drm/%s" % n) == "panthor"]
        r = self.rights("/dev/mali0")
        if r is None:
            if panthor:
                g["driver"] = "panthor"
                self.say("no", "gpu", "%s: not usable. This kernel has the open driver \"panthor\" (%s); the engine only "
                         "speaks to the board maker's driver (/dev/mali0), which the makers' own kernels 5.10 and 6.1 have. "
                         "The engine says \"gpu: open failed\" and goes on without it" % (name, panthor[0]))
            else:
                self.say("no", "gpu", "%s: not usable, /dev/mali0 is missing: the kernel has no driver for it, or this "
                         "container was not given the device" % name)
            return False
        version = (self.read("/sys/module/bifrost_kbase/version", "") or "").strip()
        info = (self.read("/sys/class/misc/mali0/device/gpuinfo", "") or "").strip()
        m = re.search(r"\(UK version ([0-9]{1,5})\.([0-9]{1,5})\)$", version)
        uk = (int(m.group(1)), int(m.group(2))) if m else None
        g.update(driver="kbase", version=version or None, uk=list(uk) if uk else None, product=info or None, rights=r[0])
        what = "/dev/mali0, %s, driver %s" % (info or "model not shown", version or "version not shown")
        if not r[0]:
            self.say("no", "gpu", "%s: found (%s), but this user may not use it: %s" % (name, what, r[1]))
            return False
        # gpuinfo_show prints the architecture major and minor in separate
        # bytes on g25p0 (0x0A080607). The ioctl gives four nibbles (0xA867).
        # The model name alone does not tell the architecture minor.
        model = re.fullmatch(r".+ ([0-9]+) cores r[0-9]+p[0-9]+ 0x([0-9a-fA-F]{4,8})", info)
        if not model:
            self.say("warn", "gpu", "%s: cannot check its architecture and core count (%s). Not counted" % (name, what))
            return False
        product = int(model[2], 16)
        arch = product >> 16 if product > 0xffff else ((product >> 12) << 8) | ((product >> 8) & 15)
        if arch != 0x0a08 or not int(model[1]):
            self.say("no", "gpu", "%s: not usable (%s). The engine needs architecture 10.8 and at least one shader core" % (name, what))
            return False
        if uk is None:
            self.say("warn", "gpu", "%s: found (%s), but its driver's version cannot be read without waking the GPU, "
                     "which this script does not do: not counted. The engine tests it itself and says \"gpu    : off\" if "
                     "it cannot use it" % (name, what))
            return False
        if uk[0] != 1:
            self.say("no", "gpu", "%s: incompatible UK major version (%s). The engine needs UK 1.x, minor 25 or newer" % (name, what))
            return False
        if uk < UK_NEED:
            g["too_old"] = True
            self.say("no", "gpu", "%s: not usable (%s): the kernel's driver for it is too old; the engine needs interface "
                     "1.25 or later. The engine says so and goes on without it" % (name, what))
            self.say("no", "kernel", "too old for the GPU: %s. %s" % (self.facts.get("kernel") or "this kernel", KERNELS))
            return False
        # g25p0 also accepts a module parameter, a device-tree name or a built-in image.
        release = version.split()[0]
        files = ["mali_csffw.bin"]
        if re.fullmatch(r"[A-Za-z0-9_.-]+", release):
            files.insert(0, release + ".mali_csffw.bin")
        fw = [os.path.join(d, f) for d in ("/lib/firmware", "/usr/lib/firmware", "/vendor/etc/firmware")
              for f in files if os.path.exists(self.p(os.path.join(d, f)))]
        g["firmware"] = fw[0] if fw else None
        g["usable"] = True
        self.say("ok" if uk in UK_READ else "warn", "gpu", "%s: usable (%s%s); possible firmware file: %s" % (
            name, what, "" if uk in UK_READ else "; this version was not looked at, so this is not certain",
            fw[0] if fw else "not found here (it may be built into the kernel)"))
        return True

    def driver_of(self, sysdir):
        try:
            return os.path.basename(os.readlink(self.p(sysdir + "/device/driver")))
        except OSError:
            return None

    def npu(self):
        n = {"node": None, "usable": False}
        self.facts["npu"] = n
        name = "neural processor (NPU)"
        nodes = ["renderD%d" % i for i in range(128, 136)]      # npu.s: renderD128 .. 135
        others, found = [], None
        for node in nodes:
            if not os.path.exists(self.p("/dev/dri/" + node)):
                continue
            drv = self.driver_of("/sys/class/drm/" + node)
            if drv == "RKNPU":
                found = node
                break
            others.append("%s is %s" % (node, drv or "of an unknown driver"))
        if found is None:
            rocket = [a for a in self.ls("/sys/class/accel") if self.driver_of("/sys/class/accel/" + a) == "rocket"]
            if rocket:
                n["driver"] = "rocket"
                self.say("no", "npu", "%s: not usable. This kernel has the open driver \"rocket\" (/dev/accel/%s); the engine "
                         "only speaks to the board maker's driver \"rknpu\". The engine says \"npu    : off (no rknpu device)\" "
                         "and goes on without it" % (name, rocket[0]))
            else:
                self.say("no", "npu", "%s: not usable, the kernel shows no device of the driver \"rknpu\" among "
                         "/dev/dri/renderD128 to 135%s%s" % (name, " (%s)" % ", ".join(others) if others else "",
                         "; there is /dev/rknpu, the driver's other form, which the engine does not use"
                         if os.path.exists(self.p("/dev/rknpu")) else ""))
            return False
        path = "/dev/dri/" + found
        n["node"] = path
        r = self.rights(path)
        if r is None:
            self.say("no", "npu", "cannot stat %s any more" % path)
            return False
        if not r[0]:
            n["rights"] = False
            self.say("no", "npu", "%s: found (%s), but this user may not use it: %s" % (name, path, r[1]))
            return False
        try:
            drv, major, minor, patch = drm_version(self.p(path))
        except OSError as e:
            self.say("no", "npu", "%s: %s does not answer the question for its driver's name (%s)"
                     % (name, path, errno.errorcode.get(e.errno, e.errno)))
            return False
        ver = (major, minor, patch)
        n.update(driver=drv, version=list(ver), rights=True)
        if drv != "rknpu":
            self.say("no", "npu", "%s: %s belongs to the driver \"%s\", not \"rknpu\"" % (name, path, drv))
            return False
        heap = self.rights("/dev/dma_heap/system")
        n["dma_heap"] = bool(heap and heap[0])
        heap_txt = ("its fast source of memory (/dev/dma_heap/system) can be used" if heap and heap[0] else
                    "its fast source of memory (/dev/dma_heap/system) %s: the engine may start more slowly"
                    % ("may not be used by this user (%s)" % heap[1] if heap else "is missing"))
        if ver < NPU_DOMAINS:
            n["limited"] = True
            self.say("warn", "npu", "%s: found (%s, driver rknpu %d.%d.%d), but the driver is older than 0.9.6: the engine "
                     "tries one IOMMU domain only. If its buffers cannot fit, it runs without the NPU. Not measured, not counted; %s" % ((name, path) + ver + (heap_txt,)))
            return False
        n["usable"] = True
        self.say("ok" if ver == NPU_MEASURED else "warn", "npu", "%s: usable (%s, driver rknpu %d.%d.%d%s); %s" % (
            (name, path) + ver + ("" if ver == NPU_MEASURED else "; the engine was measured with 0.9.8 only", heap_txt)))
        return True

    def thermal(self):
        zones = []
        for z in self.ls("/sys/class/thermal"):
            if z.startswith("thermal_zone"):
                t = self.read("/sys/class/thermal/%s/temp" % z)
                if t is not None and t.strip().lstrip("-").isdigit():
                    zones.append((z, (self.read("/sys/class/thermal/%s/type" % z, "") or "").strip(), int(t) / 1000.0))
        self.facts["thermal"] = [{"zone": z, "type": k, "celsius": c} for z, k, c in zones]
        if zones:
            self.say("ok", "heat", "%d temperature sensors can be read, the hottest shows %.0f C (%s)" % (
                len(zones), max(c for _, _, c in zones), max(zones, key=lambda x: x[2])[1] or "?"))
        else:
            self.say("warn", "heat", "no temperature sensor can be read (/sys/class/thermal/thermal_zone*/temp): the options "
                     "that wait for the board to cool down cannot work (--rest ends with an error; serve.py --cool waits "
                     "for nothing)")
        # rest_init opens only thermal_zone0 .. thermal_zone15. serve.py
        # looks at all zones, and initially regards zero as no reading.
        first = {"thermal_zone%d" % i for i in range(16)}
        rest = any(z in first and c > 0 for z, _, c in zones)
        cool = any(c > 0 for _, _, c in zones)
        if zones and not rest:
            self.say("warn", "heat", "--rest needs a positive reading from thermal_zone0 to thermal_zone15")
        return rest, cool

    def limits(self):
        govs = sorted({(self.read("/sys/devices/system/cpu/cpufreq/%s/scaling_governor" % p, "") or "").strip()
                       for p in self.ls("/sys/devices/system/cpu/cpufreq") if p.startswith("policy")} - {""})
        self.facts["governors"] = govs
        if govs and govs != ["performance"]:
            self.say("warn", "speed", "the processor's clock is set by the rule \"%s\": the engine works, but its speeds were "
                     "measured with the rule \"performance\"" % "/".join(govs))
        elif govs:
            self.say("ok", "speed", "the processor's clock is set by the rule \"performance\", as when the engine was measured")
        mx = (self.read("/sys/fs/cgroup/memory.max", "") or "").strip()
        if mx.isdigit():
            self.facts["cgroup_memory_mib"] = int(mx) >> 20
            self.say("warn", "container", "this container may use %d MiB of memory; the engine does not see that limit and "
                     "may be stopped by the system when it takes more" % (int(mx) >> 20))
        over = (self.read("/proc/sys/vm/overcommit_memory", "") or "").strip()
        if over == "2":
            self.facts["overcommit"] = 2
            self.say("warn", "memory2", "vm.overcommit_memory = 2. Allocation of private buffers may fail")

    # --- all ----------------------------------------------------------------------------------------------------
    def run(self):
        rk = self.soc()
        cpu = self.cpu()
        pages = self.memory()
        gpu = self.gpu() if rk and pages else False
        npu = self.npu() if rk and pages else False
        if not rk or not pages:
            self.facts.setdefault("gpu", {"usable": False})
            self.facts.setdefault("npu", {"usable": False})
        rest, cool = self.thermal()
        self.limits()
        leave = []
        if not npu:
            leave += ["--npu", "--npu-any", "--npu-att", "--npu-docs", "--npu-mem"]
        if not gpu:
            leave += ["--gpu", "--gpu-direct", "--gpu-ahead", "--wave"]
        if not rest:
            leave.append("--rest")
        if not cool:
            leave.append("serve.py --cool")
        if not cpu:
            status, run = 2, "no suggested command: the processor did not pass these checks"
        else:
            status = 0 if (gpu and npu) else 1
            run = "build/asm-llm-arm64 -m <model.asmbin>" + (" --npu" if npu else "") + (" --gpu-direct" if gpu else "")
        if leave:
            self.say("warn" if cpu else "no", "options", "leave out these options of the engine: " + " ".join(leave))
        self.facts.update(status=status, run=run, leave_out=leave,
                          use={"cpu": cpu, "gpu": bool(gpu), "npu": bool(npu)})
        self.say("ok" if status == 0 else ("warn" if status == 1 else "no"), "run", run)
        return status


def main(argv=None):
    ap = argparse.ArgumentParser(description="What the engine can use on this board. Changes nothing.")
    ap.add_argument("--root", default="/", help="a directory to read /proc, /sys, /dev and /lib from (tests)")
    ap.add_argument("--json", action="store_true", help="the same as JSON")
    args = ap.parse_args(argv)
    b = Board(args.root)
    status = b.run()
    if args.json:
        json.dump(dict(b.facts, lines=[{"level": l, "subject": s, "text": t} for l, s, t in b.lines]), sys.stdout, indent=1)
        sys.stdout.write("\n")
    else:
        for level, subject, text in b.lines:
            sys.stdout.write("%-4s %-10s %s\n" % (level, subject.rstrip("2") + ":", text))
    return status


if __name__ == "__main__":
    sys.exit(main())
