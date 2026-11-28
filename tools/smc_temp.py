"""smc_temp.py —— 不 用 root 读 SMC: 温度 / 风扇 转速.

为什么: 这 台 249 (M5 Ultra 96G) 满速 跑 7 秒 就 掉 到 1/7 算力, 空闲 又 立刻 回 来.
    要 确认 是 "散热/功耗 降频" 还是 "软件 问题" —— 就 看 温度 和 风扇.

用法:  python3 tools/smc_temp.py
"""
import ctypes
import struct
import sys


IOKIT = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/IOKit.framework/IOKit")
CORE = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
KERNEL = ctypes.CDLL(None)


class SMCKey(ctypes.Structure):
    _fields_ = [("key", ctypes.c_uint32),
                ("dataSize", ctypes.c_uint32),
                ("dataType", ctypes.c_uint32),
                ("dataAttributes", ctypes.c_uint8)]


class SMCParam(ctypes.Structure):
    _fields_ = [("key", SMCKey),
                ("data", ctypes.c_uint8 * 32)]


def key_code(name):
    return ((ord(name[0]) << 24) | (ord(name[1]) << 16) | (ord(name[2]) << 8) | ord(name[3]))


def key_type(name):
    return ((ord(name[0]) << 24) | (ord(name[1]) << 16) | (ord(name[2]) << 8) | ord(name[3]))


def connect():
    IOServiceMatching = IOKIT.IOServiceMatching
    IOServiceMatching.restype = ctypes.c_void_p
    IOServiceMatching.argtypes = [ctypes.c_char_p]
    IOKIT.IOServiceGetMatchingService.restype = ctypes.c_uint32
    IOKIT.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    IOKIT.IOServiceOpen.restype = ctypes.c_int
    IOKIT.IOServiceOpen.argtypes = [ctypes.c_uint32, ctypes.c_uint32,
                                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    task = ctypes.c_uint32.in_dll(KERNEL, "mach_task_self_").value
    svc = IOKIT.IOServiceGetMatchingService(ctypes.c_uint32(0), IOServiceMatching(b"AppleSMC"))
    if not svc:
        raise RuntimeError("no AppleSMC")
    conn = ctypes.c_uint32(0)
    rc = IOKIT.IOServiceOpen(ctypes.c_uint32(svc), ctypes.c_uint32(task),
                             ctypes.c_uint32(0), ctypes.byref(conn))
    if rc != 0:
        raise RuntimeError("IOServiceOpen rc=%d" % rc)
    return conn


def read(conn, name):
    IOKIT.IOConnectCallStructMethod.restype = ctypes.c_int
    IOKIT.IOConnectCallStructMethod.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    inp = SMCParam()
    inp.key.key = key_code(name)
    inp.key.dataSize = 0
    inp.key.dataType = key_type("sp78")
    inp.key.dataAttributes = 0
    out = SMCParam()
    size = ctypes.c_size_t(ctypes.sizeof(out))
    ret = IOKIT.IOConnectCallStructMethod(
        conn, 2, ctypes.byref(inp), ctypes.sizeof(inp), ctypes.byref(out), ctypes.byref(size))
    if ret != 0:
        return None
    raw = bytes(out.data[:out.key.dataSize])
    t = bytes(out.data[:4])
    if t == b"sp78":
        return struct.unpack(">bb", raw[:2])[0] + struct.unpack(">bb", raw[:2])[1] / 256.0
    if t == b"fpe2":
        return struct.unpack(">f", raw[:4])[0]
    if t == b"ui8 ":
        return raw[0]
    if t == b"ui16":
        return struct.unpack(">H", raw[:2])[0]
    return raw


def main():
    conn = connect()
    keys = ["TC0P", "TG0P", "Th0H", "TA0P", "FNum", "FSAC", "Th1H", "TG0D"]
    for k in keys:
        try:
            print("%-6s = %s" % (k, read(conn, k)), flush=True)
        except Exception as e:
            print("%-6s = err %r" % (k, e), flush=True)


if __name__ == "__main__":
    main()
