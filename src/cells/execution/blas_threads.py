"""One BLAS thread for every run, so a CPU run's bits do not follow its allocation (D190).

docs/ARCHITECTURE.md, "Allocation-independent linear algebra": a CPU run's bits follow its CPU
allocation through one channel, OpenBLAS's thread count, which defaults to the CPUs of the
process's affinity and cannot exceed them. Two builds are in play: numpy's, for host work (the
binding-time Cholesky of surface_field.bind, host solves, the analysis tools), and scipy's, which
jaxlib's CPU LAPACK kernels call from inside compiled programs (@3's IMEX step factors its
node-space operator every step). On the 825-node world the binding has one bit class at 1 thread
and another shared by 2 to 16 threads; with both builds at 1 thread, a run on 4 CPUs is bitwise the
1-CPU run, so XLA's own threading moves no bits there.

At `import cells` (pin_at_import), a BLAS that loads later starts at THREADS: OpenBLAS reads
OPENBLAS_NUM_THREADS when it loads, and both builds honour it. One already loaded, when numpy came
first, is set at once by pin(). So a light module such as cells.execution.continuity, imported fresh, still
loads neither numpy nor scipy. pin() loads scipy's LAPACK first (jaxlib loads it only at its first
LAPACK call, and a limit reaches only the libraries already loaded), then sets every loaded BLAS to
THREADS through threadpoolctl. Each run entry point pins again (require_pinned), then reads the
count back and refuses the run if any loaded BLAS is not at THREADS, or if none is found.

libraries() is the run manifest's record of them: each library's API, prefix, version, kernel
architecture and thread count. The bits stay machine-dependent: OpenBLAS picks its kernels by CPU
type, so a bitwise comparison also needs the same libraries on the same kind of CPU.
"""  # noqa: E501

import os
import sys

THREADS = 1
RECORD_KEYS = ("internal_api", "prefix", "version", "architecture", "num_threads")


def pin_at_import():
    """At `import cells`: a BLAS loaded from now on starts at THREADS, and one already loaded is
    set now; numpy, scipy and threadpoolctl are imported only if numpy already is."""
    os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
    if "numpy" in sys.modules:
        pin()


def pin():
    """Every loaded BLAS at THREADS, scipy's LAPACK (jaxlib's) loaded first."""
    import scipy.linalg.cython_lapack  # noqa: F401  (loads scipy's OpenBLAS, which jaxlib calls)
    import threadpoolctl

    threadpoolctl.threadpool_limits(limits=THREADS, user_api="blas")


def libraries():
    """The loaded BLAS libraries, each as {internal_api, prefix, version, architecture,
    num_threads}: the run manifest's record."""
    import threadpoolctl

    return [
        {key: info.get(key) for key in RECORD_KEYS}
        for info in threadpoolctl.threadpool_info()
        if info.get("user_api") == "blas"
    ]


def record():
    """The run manifest's block: threadpoolctl's version and each loaded BLAS library."""
    import threadpoolctl

    return {"threadpoolctl": threadpoolctl.__version__, "libraries": libraries()}


def require_pinned(where):
    """At a run entry point: pin again, then refuse the run unless every loaded BLAS reads back at
    THREADS (D190). Returns the libraries' record."""
    from cells.definitions.specs import ConfigError  # Here: `import cells` pins before core loads.

    pin()
    found = libraries()
    wrong = [lib for lib in found if lib["num_threads"] != THREADS]
    if not found or wrong:
        raise ConfigError(
            f"{where} runs with every BLAS at {THREADS} thread, so that its bits do not follow "
            f"the CPU allocation (D190); "
            + (f"read back: {wrong}" if found else "no BLAS library was found to pin")
        )
    return found


_DEFAULT_PIN = pin
_DEFAULT_LIBRARIES = libraries
_DEFAULT_REQUIRE_PINNED = require_pinned
_CACHED_BLAS_CONTROLLERS = None
_CACHED_TCTL_IDENTITY = None
_CACHED_DL_GENERATION = None
_DL_GEN_PROBE = False  # False = uninitialized, None = unsupported, else callable.


def _init_dl_generation():
    """Initialize an O(1) dynamic-linker load/unload counter via glibc `dl_iterate_phdr`.

    Uses `ctypes.PyDLL(None)` + `PYFUNCTYPE` so the GIL stays held across the call (avoiding
    GIL/dl-lock inversion) and returns 1 on the first object to read `(dlpi_adds, dlpi_subs)`.
    Returns None on platforms without a populated `dlpi_adds`/`dlpi_subs` counter (fail closed).
    """
    if sys.platform != "linux":
        return None
    try:
        import ctypes

        class _DlPhdrInfo(ctypes.Structure):
            _fields_ = [
                ("dlpi_addr", ctypes.c_size_t),
                ("dlpi_name", ctypes.c_char_p),
                ("dlpi_phdr", ctypes.c_void_p),
                ("dlpi_phnum", ctypes.c_uint16),
                ("dlpi_adds", ctypes.c_ulonglong),
                ("dlpi_subs", ctypes.c_ulonglong),
            ]

        class _GenBox(ctypes.Structure):
            _fields_ = [
                ("ok", ctypes.c_int),
                ("adds", ctypes.c_ulonglong),
                ("subs", ctypes.c_ulonglong),
            ]

        min_size = _DlPhdrInfo.dlpi_subs.offset + ctypes.sizeof(ctypes.c_ulonglong)
        cb_type = ctypes.PYFUNCTYPE(
            ctypes.c_int, ctypes.POINTER(_DlPhdrInfo), ctypes.c_size_t, ctypes.c_void_p
        )
        libc = ctypes.PyDLL(None)
        dl_iterate_phdr = libc.dl_iterate_phdr
        dl_iterate_phdr.argtypes = [cb_type, ctypes.c_void_p]
        dl_iterate_phdr.restype = ctypes.c_int
        gen_ptr_type = ctypes.POINTER(_GenBox)

        def _cb(info, size, data):
            if size >= min_size:
                c = info.contents
                box = ctypes.cast(data, gen_ptr_type).contents
                box.ok = 1
                box.adds = c.dlpi_adds
                box.subs = c.dlpi_subs
            return 1

        static_cb = cb_type(_cb)

        def _read():
            box = _GenBox()
            dl_iterate_phdr(static_cb, ctypes.byref(box))
            return (box.adds, box.subs) if box.ok and box.adds > 0 else None

        return _read if _read() is not None else None
    except Exception:
        return None


def _dl_generation():
    """Return `(dlpi_adds, dlpi_subs)` if supported, else None (forcing fail-closed rescan)."""
    global _DL_GEN_PROBE
    if _DL_GEN_PROBE is False:
        _DL_GEN_PROBE = _init_dl_generation()
    if _DL_GEN_PROBE is None:
        return None
    try:
        return _DL_GEN_PROBE()
    except Exception:
        return None


def _unpatched_threadpoolctl(mod):
    info = getattr(mod, "threadpool_info", None)
    limits = getattr(mod, "threadpool_limits", None)
    mod_file = getattr(mod, "__file__", None)
    info_code = getattr(info, "__code__", None)
    limits_code = getattr(limits, "__code__", None) or getattr(
        getattr(limits, "__init__", None), "__code__", None
    )
    return (
        getattr(info, "__module__", None) == "threadpoolctl"
        and getattr(info, "__name__", None) == "threadpool_info"
        and not hasattr(info, "__wrapped__")
        and getattr(limits, "__module__", None) == "threadpoolctl"
        and getattr(limits, "__name__", None) == "threadpool_limits"
        and not hasattr(limits, "__wrapped__")
        and (mod_file is None or (info_code is not None and info_code.co_filename == mod_file))
        and (mod_file is None or (limits_code is not None and limits_code.co_filename == mod_file))
    )


def _capture_blas_controllers(mod):
    controller = mod.ThreadpoolController()
    return tuple(lc for lc in controller.lib_controllers if lc.user_api == "blas")


def verify_pinned(where):
    """Verify BLAS thread pinning for hot per-segment loops (e.g. LiveMotorSession.advance_to).

    After an initial full pin + read-back caches the loaded BLAS library handles, verifies live
    thread counts directly via each cached handle's C getter (`get_num_threads`) without re-parsing
    `/proc/self/maps`, gated on the dynamic linker's `(dlpi_adds, dlpi_subs)` generation so any
    newly `dlopen`'d or `dlclose`'d shared library immediately invalidates the cache. Falls back
    fail-closed to full `require_pinned(where)` whenever uncached, if loaded shared libraries
    changed or cannot be tracked, if any BLAS library reads back != THREADS, if
    `OPENBLAS_NUM_THREADS` changed, or if `blas_threads` / `threadpoolctl` hooks have been
    monkeypatched (including `@functools.wraps`).
    """
    global _CACHED_BLAS_CONTROLLERS, _CACHED_TCTL_IDENTITY, _CACHED_DL_GENERATION
    controllers = _CACHED_BLAS_CONTROLLERS
    tctl_id = _CACHED_TCTL_IDENTITY
    cached_gen = _CACHED_DL_GENERATION
    if (
        controllers
        and tctl_id is not None
        and cached_gen is not None
        and pin is _DEFAULT_PIN
        and libraries is _DEFAULT_LIBRARIES
        and require_pinned is _DEFAULT_REQUIRE_PINNED
        and os.environ.get("OPENBLAS_NUM_THREADS") == str(THREADS)
    ):
        gen = _dl_generation()
        if gen is not None and gen == cached_gen:
            import threadpoolctl

            if (
                threadpoolctl is tctl_id[0]
                and getattr(threadpoolctl, "threadpool_info", None) is tctl_id[1]
                and getattr(threadpoolctl, "threadpool_limits", None) is tctl_id[2]
            ):
                try:
                    if all(lc.get_num_threads() == THREADS for lc in controllers):
                        return [
                            {key: lc.info().get(key) for key in RECORD_KEYS} for lc in controllers
                        ]
                except Exception:
                    _CACHED_BLAS_CONTROLLERS = None
                    _CACHED_TCTL_IDENTITY = None
                    _CACHED_DL_GENERATION = None
        else:
            _CACHED_BLAS_CONTROLLERS = None
            _CACHED_TCTL_IDENTITY = None
            _CACHED_DL_GENERATION = None
    found = require_pinned(where)
    import threadpoolctl

    if (
        _unpatched_threadpoolctl(threadpoolctl)
        and pin is _DEFAULT_PIN
        and libraries is _DEFAULT_LIBRARIES
        and require_pinned is _DEFAULT_REQUIRE_PINNED
    ):
        gen_before = _dl_generation()
        captured = _capture_blas_controllers(threadpoolctl) if gen_before is not None else ()
        gen_after = _dl_generation() if captured else None
        if (
            captured
            and gen_before is not None
            and gen_before == gen_after
            and all(lc.get_num_threads() == THREADS for lc in captured)
        ):
            _CACHED_BLAS_CONTROLLERS = captured
            _CACHED_TCTL_IDENTITY = (
                threadpoolctl,
                threadpoolctl.threadpool_info,
                threadpoolctl.threadpool_limits,
            )
            _CACHED_DL_GENERATION = gen_after
        else:
            _CACHED_BLAS_CONTROLLERS = None
            _CACHED_TCTL_IDENTITY = None
            _CACHED_DL_GENERATION = None
    return found
