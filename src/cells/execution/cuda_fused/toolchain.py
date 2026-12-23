"""CUDA toolkit discovery, SM architecture profiling, and NVCC/NVRTC compilation.

Discovers CUDA dynamically via ``CELLS_CUDA_ROOT``, ``CUDA_HOME``, ``CUDA_PATH``,
the active Python environment (``sys.prefix`` under ``nvidia/cu13``,
``nvidia/cuda_nvcc``, ``nvidia/cu12``), standard ``/usr/local/cuda*`` paths, and
``PATH`` (``shutil.which("nvcc")``). Never hardcodes user or workspace paths.
"""

from __future__ import annotations

import ctypes as ct
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path


class CudaToolchainError(RuntimeError):
    """Raised when a required CUDA compiler, library, or GPU device is unavailable."""


@dataclass(frozen=True)
class GpuArchProfile:
    """Architecture metadata used for L2-aware chunking and launch geometry."""

    sm_major: int
    sm_minor: int
    arch: str
    family: str
    l2_cache_bytes: int
    max_shared_mem_per_sm_bytes: int
    recommended_threads_per_block: int = 64


# Known high-throughput IEEE-754 FP64 GPU profiles (plus clean generic fallback).
_ARCH_PROFILES: dict[str, GpuArchProfile] = {
    "sm_80": GpuArchProfile(8, 0, "sm_80", "Ampere", 40 * 1024 * 1024, 164 * 1024, 64),
    "sm_86": GpuArchProfile(8, 6, "sm_86", "Ampere", 6 * 1024 * 1024, 100 * 1024, 64),
    "sm_89": GpuArchProfile(8, 9, "sm_89", "Ada", 48 * 1024 * 1024, 100 * 1024, 64),
    "sm_90": GpuArchProfile(9, 0, "sm_90", "Hopper", 50 * 1024 * 1024, 227 * 1024, 64),
    "sm_90a": GpuArchProfile(9, 0, "sm_90a", "Hopper", 50 * 1024 * 1024, 227 * 1024, 64),
    "sm_100": GpuArchProfile(10, 0, "sm_100", "Blackwell", 64 * 1024 * 1024, 227 * 1024, 64),
}


def arch_profile_for(arch: str) -> GpuArchProfile:
    """Return architecture parameters for an ``sm_XY`` target string."""
    key = arch.strip().lower()
    if key in _ARCH_PROFILES:
        return _ARCH_PROFILES[key]
    m = re.fullmatch(r"sm_(\d+)(\d)[a-z]?", key)
    if not m:
        raise CudaToolchainError(f"Unsupported CUDA architecture string: {arch!r}")
    major, minor = int(m.group(1)), int(m.group(2))
    return GpuArchProfile(
        sm_major=major,
        sm_minor=minor,
        arch=key,
        family=f"sm_{major}{minor}",
        l2_cache_bytes=32 * 1024 * 1024,
        max_shared_mem_per_sm_bytes=96 * 1024,
        recommended_threads_per_block=64,
    )


@dataclass(frozen=True)
class PtxasKernelMetrics:
    """Parsed ``ptxas -v`` register, spill, and memory diagnostics for one kernel."""

    name: str
    registers: int
    spill_stores_bytes: int
    spill_loads_bytes: int
    smem_bytes: int
    cmem_bytes: int


@dataclass(frozen=True)
class PtxasDiagnostics:
    """Structured summary of ``nvcc --ptxas-options=-v`` compiler output."""

    raw_log: str
    kernels: tuple[PtxasKernelMetrics, ...]

    @property
    def max_registers(self) -> int:
        return max((k.registers for k in self.kernels), default=0)

    @property
    def total_spill_bytes(self) -> int:
        return sum(k.spill_stores_bytes + k.spill_loads_bytes for k in self.kernels)


_PTXAS_ENTRY_RE = re.compile(r"Compiling entry function '([^']+)'")
_PTXAS_FUNC_PROPS_RE = re.compile(r"Function properties for\s+(\S+)")
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers")
_PTXAS_SPILL_RE = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes smem")
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes cmem")


def parse_ptxas_log(raw_log: str) -> PtxasDiagnostics:
    """Parse ``ptxas -v`` lines into per-kernel register/spill/memory records.

    ``ptxas`` emits cumulative spill bytes on the entry function's own
    ``Function properties`` line followed by separate blocks for ``__noinline__``
    callees; only the entry function's cumulative spill record is counted.
    """
    kernels: list[PtxasKernelMetrics] = []
    cur_name: str | None = None
    seen_entry_props = False
    in_entry_props = False
    regs = 0
    spill_st = 0
    spill_ld = 0
    smem = 0
    cmem = 0

    def _flush() -> None:
        nonlocal cur_name, seen_entry_props, in_entry_props, regs, spill_st, spill_ld, smem, cmem
        if cur_name is not None:
            kernels.append(
                PtxasKernelMetrics(
                    name=cur_name,
                    registers=regs,
                    spill_stores_bytes=spill_st,
                    spill_loads_bytes=spill_ld,
                    smem_bytes=smem,
                    cmem_bytes=cmem,
                )
            )
            cur_name = None
            seen_entry_props = False
            in_entry_props = False
            regs = spill_st = spill_ld = smem = cmem = 0

    for line in raw_log.splitlines():
        m_entry = _PTXAS_ENTRY_RE.search(line)
        if m_entry:
            _flush()
            cur_name = m_entry.group(1)
            continue
        if cur_name is None:
            continue
        m_props = _PTXAS_FUNC_PROPS_RE.search(line)
        if m_props:
            fn_name = m_props.group(1).strip("'\"")
            if not seen_entry_props and fn_name == cur_name:
                in_entry_props = True
                seen_entry_props = True
            else:
                in_entry_props = False
            continue
        m_spill = _PTXAS_SPILL_RE.search(line)
        if m_spill and (in_entry_props or not seen_entry_props):
            spill_st = int(m_spill.group(1))
            spill_ld = int(m_spill.group(2))
            in_entry_props = False
            seen_entry_props = True
        m_regs = _PTXAS_REGS_RE.search(line)
        if m_regs:
            regs = int(m_regs.group(1))
            m_smem = _PTXAS_SMEM_RE.search(line)
            if m_smem:
                smem = int(m_smem.group(1))
            cmem = sum(int(x) for x in _PTXAS_CMEM_RE.findall(line))

    _flush()
    return PtxasDiagnostics(raw_log=raw_log, kernels=tuple(kernels))


def detect_arch(device_index: int = 0, *, default: str | None = "sm_89") -> str:
    """Detect the SM architecture of a visible GPU via ``CELLS_CUDA_ARCH`` or ``nvidia-smi``."""
    override = os.environ.get("CELLS_CUDA_ARCH", "").strip()
    if override:
        arch_profile_for(override)  # validate syntax
        return override.lower()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if lines:
            idx = min(max(int(device_index), 0), len(lines) - 1)
            major, minor = lines[idx].split(".")
            return f"sm_{int(major)}{int(minor)}"
    except Exception:
        pass
    if default is not None:
        return default
    raise CudaToolchainError("No CUDA GPU detected via nvidia-smi and CELLS_CUDA_ARCH is unset")


def discover_cuda_candidates(
    *,
    env: dict[str, str] | None = None,
    python_prefix: Path | None = None,
) -> tuple[Path, ...]:
    """Return ordered, de-duplicated candidate CUDA toolkit root directories."""
    env_map = os.environ if env is None else env
    prefix = Path(sys.prefix) if python_prefix is None else Path(python_prefix)
    raw: list[Path] = []

    # 1. Explicit environment overrides
    for env_key in ("CELLS_CUDA_ROOT", "CUDA_HOME", "CUDA_PATH"):
        val = env_map.get(env_key, "").strip()
        if val:
            raw.append(Path(val))

    # 2. Active Python environment NVIDIA CUDA wheel bundles
    for sub in ("nvidia/cu13", "nvidia/cuda_nvcc", "nvidia/cu12"):
        for match in sorted(prefix.glob(f"lib/python*/site-packages/{sub}")):
            raw.append(match)
        direct = prefix / "Lib" / "site-packages" / sub
        if direct.is_dir():
            raw.append(direct)

    # 3. Standard system installations
    usr_local = Path("/usr/local")
    if (usr_local / "cuda").exists():
        raw.append(usr_local / "cuda")
    if usr_local.is_dir():
        for match in sorted(usr_local.glob("cuda-*"), reverse=True):
            raw.append(match)

    # 4. PATH lookup for nvcc
    nvcc_in_path = shutil.which("nvcc")
    if nvcc_in_path:
        raw.append(Path(nvcc_in_path).resolve().parent.parent)

    deduped: list[Path] = []
    seen: set[str] = set()
    for cand in raw:
        key = str(cand)
        if key not in seen:
            seen.add(key)
            deduped.append(cand)
    return tuple(deduped)


def default_cache_dir() -> Path:
    """Return the build cache directory for compiled fused CUDA libraries."""
    override = os.environ.get("CELLS_CUDA_CACHE_DIR", "").strip()
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    target = base / "cells" / "cuda_fused"
    try:
        target.mkdir(parents=True, exist_ok=True)
        return target
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "cells_cuda_fused_cache"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


@dataclass(frozen=True)
class CudaToolchain:
    """Discovered CUDA compiler and runtime libraries for fused backend builds."""

    nvcc: Path
    cuda_root: Path
    include_dir: Path
    lib_dir: Path
    cudart_so: Path
    nvrtc_so: Path | None
    arch: str
    nvcc_version: str
    arch_profile: GpuArchProfile

    def compile_shared(
        self,
        cu_source: Path,
        out_so: Path,
        include_dirs: tuple[Path, ...] = (),
        *,
        fmad: bool = False,
        maxrregcount: int | None = None,
        extra_flags: tuple[str, ...] = (),
    ) -> tuple[tuple[str, ...], PtxasDiagnostics]:
        """Compile a CUDA C++17 source into a position-independent shared library."""
        if maxrregcount is not None and int(maxrregcount) <= 0:
            raise ValueError("maxrregcount must be a positive integer")
        out_so.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.nvcc),
            "-O3",
            "-std=c++17",
            f"-arch={self.arch}",
            f"--fmad={'true' if fmad else 'false'}",
            *([] if maxrregcount is None else [f"-maxrregcount={int(maxrregcount)}"]),
            "--shared",
            "--ptxas-options=-v",
            "-Xcompiler",
            "-fPIC,-O3,-ffp-contract=off,-Wall,-Wextra",
            "-I",
            str(self.include_dir),
        ]
        for inc in include_dirs:
            cmd.extend(["-I", str(inc)])
        cmd.extend(extra_flags)
        cmd.extend(
            [
                str(cu_source),
                "-L",
                str(self.lib_dir),
                "-Xlinker",
                f"-rpath,{self.lib_dir}",
                f"-l:{self.cudart_so.name}",
                "-o",
                str(out_so),
            ]
        )
        env = os.environ.copy()
        env["PATH"] = f"{self.cuda_root / 'bin'}:{env.get('PATH', '')}"
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        combined = proc.stdout + "\n" + proc.stderr
        log_tmp = out_so.parent / f".ptxas.{os.getpid()}.{threading.get_ident()}.log.tmp"
        log_tmp.write_text(combined, encoding="utf-8")
        os.replace(log_tmp, out_so.parent / "ptxas.log")
        if proc.returncode != 0:
            raise CudaToolchainError(
                f"nvcc compilation failed (rc={proc.returncode}):\n{combined.strip()}"
            )
        return tuple(cmd), parse_ptxas_log(combined)

    def compile_nvrtc_ptx(
        self,
        source_code: str,
        name: str = "fused_kernel.cu",
        *,
        include_dirs: tuple[Path, ...] = (),
        fmad: bool = False,
        extra_options: tuple[str, ...] = (),
    ) -> tuple[bytes, str]:
        """Compile CUDA C++17 source to PTX in-process via ``libnvrtc``."""
        if self.nvrtc_so is None or not self.nvrtc_so.is_file():
            raise CudaToolchainError("libnvrtc shared library not found in discovered CUDA toolkit")
        nvrtc = ct.CDLL(str(self.nvrtc_so))
        prog = ct.c_void_p()

        nvrtc.nvrtcCreateProgram.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_char_p,
            ct.c_char_p,
            ct.c_int,
            ct.POINTER(ct.c_char_p),
            ct.POINTER(ct.c_char_p),
        ]
        nvrtc.nvrtcCreateProgram.restype = ct.c_int
        nvrtc.nvrtcCompileProgram.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)]
        nvrtc.nvrtcCompileProgram.restype = ct.c_int
        nvrtc.nvrtcGetProgramLogSize.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
        nvrtc.nvrtcGetProgramLogSize.restype = ct.c_int
        nvrtc.nvrtcGetProgramLog.argtypes = [ct.c_void_p, ct.c_char_p]
        nvrtc.nvrtcGetProgramLog.restype = ct.c_int
        nvrtc.nvrtcGetPTXSize.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
        nvrtc.nvrtcGetPTXSize.restype = ct.c_int
        nvrtc.nvrtcGetPTX.argtypes = [ct.c_void_p, ct.c_char_p]
        nvrtc.nvrtcGetPTX.restype = ct.c_int
        nvrtc.nvrtcDestroyProgram.argtypes = [ct.POINTER(ct.c_void_p)]
        nvrtc.nvrtcDestroyProgram.restype = ct.c_int

        rc = nvrtc.nvrtcCreateProgram(
            ct.byref(prog),
            source_code.encode("utf-8"),
            name.encode("utf-8"),
            0,
            None,
            None,
        )
        if rc != 0:
            raise CudaToolchainError(f"nvrtcCreateProgram failed with status {rc}")

        try:
            opts = [
                "--std=c++17",
                f"--gpu-architecture=compute_{self.arch_profile.sm_major}{self.arch_profile.sm_minor}",
                f"--fmad={'true' if fmad else 'false'}",
                f"-I{self.include_dir}",
                *(f"-I{inc}" for inc in include_dirs),
                *extra_options,
            ]
            c_opts = (ct.c_char_p * len(opts))(*(o.encode("utf-8") for o in opts))
            compile_rc = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)

            log_size = ct.c_size_t(0)
            nvrtc.nvrtcGetProgramLogSize(prog, ct.byref(log_size))
            log_buf = ct.create_string_buffer(max(1, log_size.value))
            if log_size.value > 0:
                nvrtc.nvrtcGetProgramLog(prog, log_buf)
            log_text = log_buf.value.decode("utf-8", errors="replace")

            if compile_rc != 0:
                raise CudaToolchainError(
                    f"nvrtcCompileProgram failed with status {compile_rc}:\n{log_text}"
                )

            ptx_size = ct.c_size_t(0)
            ptx_rc = nvrtc.nvrtcGetPTXSize(prog, ct.byref(ptx_size))
            if ptx_rc != 0:
                raise CudaToolchainError(f"nvrtcGetPTXSize failed with status {ptx_rc}")
            ptx_buf = ct.create_string_buffer(ptx_size.value)
            ptx_rc = nvrtc.nvrtcGetPTX(prog, ptx_buf)
            if ptx_rc != 0:
                raise CudaToolchainError(f"nvrtcGetPTX failed with status {ptx_rc}")
            return ptx_buf.raw.rstrip(b"\x00"), log_text
        finally:
            nvrtc.nvrtcDestroyProgram(ct.byref(prog))


def find_toolchain(*, arch: str | None = None) -> CudaToolchain:
    """Locate ``nvcc``, CUDA headers, ``libcudart``, and optional ``libnvrtc``."""
    for root in discover_cuda_candidates():
        nvcc = root / "bin" / "nvcc"
        inc = root / "include"
        lib = root / "lib"
        if not lib.is_dir():
            lib = root / "lib64"
        if not (nvcc.is_file() and (inc / "cuda_runtime.h").is_file() and lib.is_dir()):
            continue
        cudarts = sorted(lib.glob("libcudart.so*"))
        if not cudarts:
            continue
        nvrtcs = sorted(lib.glob("libnvrtc.so*"))
        ver_out = subprocess.check_output([str(nvcc), "--version"], text=True)
        ver_line = next(
            (ln.strip() for ln in ver_out.splitlines() if "release" in ln),
            ver_out.strip(),
        )
        target_arch = detect_arch() if arch is None else arch.strip().lower()
        profile = arch_profile_for(target_arch)
        return CudaToolchain(
            nvcc=nvcc,
            cuda_root=root,
            include_dir=inc,
            lib_dir=lib,
            cudart_so=cudarts[0],
            nvrtc_so=nvrtcs[0] if nvrtcs else None,
            arch=profile.arch,
            nvcc_version=ver_line,
            arch_profile=profile,
        )

    raise CudaToolchainError(
        "CUDA toolkit (nvcc + cuda_runtime.h + libcudart) not found. "
        "Set CELLS_CUDA_ROOT or CUDA_HOME, or install a CUDA toolkit in the active environment."
    )


def has_cuda_toolchain() -> bool:
    """Return True if a usable CUDA compiler and runtime library are discoverable."""
    try:
        find_toolchain()
        return True
    except CudaToolchainError:
        return False


def has_cuda_gpu() -> bool:
    """Return True if ``nvidia-smi`` reports at least one accessible CUDA GPU."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return bool(out.splitlines())
    except Exception:
        return False
