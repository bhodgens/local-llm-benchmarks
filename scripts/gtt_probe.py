import ctypes, sys
n = int(float(sys.argv[1]) * 2**30)
hip = ctypes.CDLL("libamdhip64.so")
rc = hip.hipInit(0)
cnt = ctypes.c_int(0); hip.hipGetDeviceCount(ctypes.byref(cnt))
print("hipInit rc", rc, "devices", cnt.value)
hip.hipSetDevice(0)
buf = ctypes.c_void_p(0)
rc = hip.hipMalloc(ctypes.byref(buf), ctypes.c_size_t(n))
print(f"hipMalloc {sys.argv[1]}GiB rc={rc}")
if rc == 0:
    free = ctypes.c_size_t(0); total = ctypes.c_size_t(0)
    # hipMemGetInfo
    rc2 = hip.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total))
    print("memgetinfo rc", rc2, "free_GiB", round(free.value/2**30,2), "total_GiB", round(total.value/2**30,2))
    hip.hipFree(buf)
sys.exit(0 if rc == 0 else 1)
