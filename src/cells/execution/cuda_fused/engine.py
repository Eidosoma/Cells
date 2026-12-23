"""Python runtime wrapper for the fused graph-to-CUDA execution backend.

Provides:
- Content-addressed compiled ``.so`` caching keyed by IR SHA-256, SM arch, FMA
  mode, register cap, NVCC version, and codegen/kernel source hashes,
- Auto-dispatch between coalesced SoA ``thread-per-cell`` (``B >= 512``) and
  SMEM-resident 32-lane ``warp-per-cell`` (``B < 512``, e.g. ``B = 1..256``),
- L2-aware batch chunking (SM 8.9 48 MiB / SM 9.0 50 MiB),
- Outer ``cudaGraph_t`` window pipeline capture & launch,
- Explicit ``exact_log=True`` audit mode vs zero-division cached-log secant heat,
- Cross-key batched ``K * 16`` Chebyshev calibration in one GPU launch,
- On-GPU Philox-4x32-10 event tape generation,
- Multi-GPU batch sharding via ``MultiGpuFusedEngine`` (``cudaSetDevice`` per
  shard for ``4x GH200`` nodes and multi-shard verification on single-GPU hosts).
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .codegen import emit_graph_header
from .graph_ir import (
    ChebyshevPolicyTable,
    FusedGraphIR,
    PhiloxTapeSpec,
    PolicyMode,
    WorldFieldParams,
    build_chebyshev_grid,
    parse_policy_mode,
    plan_device_shards,
    plan_l2_batch_chunk,
)
from .toolchain import (
    CudaToolchain,
    CudaToolchainError,
    PtxasDiagnostics,
    default_cache_dir,
    find_toolchain,
    parse_ptxas_log,
)

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"


class CudaExecutionError(RuntimeError):
    """Raised when a CUDA kernel or runtime call fails or receives invalid inputs."""


def make_view_names(n_shafts: int = 5) -> tuple[str, ...]:
    """Return the neutral view column names for a ``n_shafts``-motor swimmer."""
    return (
        "time_s",
        "x",
        "y",
        "z",
        "hx",
        "hy",
        "hz",
        "tx",
        "ty",
        "tz",
        "remaining",
        "angular",
        "free_s",
        "cw",
        "entries",
        "returns",
        "turns",
        "distance_um",
        "held_uM",
        "exposure_uM_s",
        "speed_um_s",
        "energy_ratio",
        "pH",
        "pmf_mV",
        "voltage_mV",
        "redox_fraction",
        "activity",
        "surrogate_log",
        "fixed_transport_mM",
        "leak_mM",
        "shaft_mM",
        "body_heat_pJ",
        "bath_pJ",
        "fluid_heat_pJ",
        "shaft_work_pJ",
        "reaction_heat_pJ",
        "additional_bath_pJ",
        "fuel_G_pJ",
        "minimum_step_heat_pJ",
        "minimum_biochemical_uM",
        "minimum_pool_mM",
        "minimum_energy_ratio",
        "substeps",
        "arc_ends",
        "last_dt_s",
        "minimum_acceptor_mM",
        "signal_charge_mM",
        "reference_log_substrate",
        "molecular_log_substrate",
        "reference_substrate_mM",
        "molecular_substrate_mM",
        *(f"motor{i}" for i in range(n_shafts)),
        *(f"occupancy{i}" for i in range(n_shafts)),
        *(f"sites{i}" for i in range(n_shafts)),
    )


def make_event_names(n_shafts: int = 5) -> tuple[str, ...]:
    """Return the neutral event column names for a ``n_shafts``-motor swimmer."""
    return (
        "time_s",
        "shaft",
        "token",
        "draw",
        "threshold",
        "duration",
        "angle",
        "azimuth",
        "applied",
        "free",
        "ready",
        "switch",
        "start",
        "cw_before",
        "arc_before",
        "x",
        "hx",
        "field",
        "energy_ratio",
        "pmf_mV",
        *(f"token{i}" for i in range(n_shafts)),
        *(f"rate{i}" for i in range(n_shafts)),
    )


VIEW_NAMES = make_view_names(5)
VIEW_ROW = {name: i for i, name in enumerate(VIEW_NAMES)}
EVENT_NAMES = make_event_names(5)
EVENT_COL = {name: i for i, name in enumerate(EVENT_NAMES)}


def resolve_kernel_mode(
    batch_size: int,
    kernel_mode: int | str = "auto",
    *,
    auto_warp_max_batch: int = 511,
) -> int:
    """Resolve ``kernel_mode`` into ``0`` (thread-per-cell) or ``1`` (warp-per-cell).

    In ``auto`` mode: ``B < 512`` (including ``B = 1..256``) uses 32-lane SMEM
    warp-per-cell; ``B >= 512`` uses coalesced SoA thread-per-cell.
    """
    if isinstance(kernel_mode, str):
        key = kernel_mode.strip().lower()
        if key == "auto":
            return 1 if int(batch_size) <= int(auto_warp_max_batch) else 0
        if key in ("thread", "thread_per_cell", "soa"):
            return 0
        if key in ("warp", "warp_per_cell", "smem"):
            return 1
        raise ValueError(f"Unsupported kernel_mode: {kernel_mode!r}")
    mode_i = int(kernel_mode)
    if mode_i not in (0, 1):
        raise ValueError(f"kernel_mode must be 0 (thread) or 1 (warp), got {kernel_mode!r}")
    return mode_i


def _ptr(arr: np.ndarray | None, ctype: type = ct.c_double):
    if arr is None:
        return ct.POINTER(ctype)()
    return arr.ctypes.data_as(ct.POINTER(ctype))


@dataclass(frozen=True)
class CudaDeviceInfo:
    """Runtime CUDA device properties queried from ``cudaGetDeviceProperties``."""

    device_id: int
    sm_major: int
    sm_minor: int
    sm_count: int
    l2_cache_bytes: int
    total_global_mem_bytes: int


@dataclass
class BatchResult:
    """Outputs and phase timings from a batched fused CUDA trajectory run."""

    final_view: np.ndarray            # [B, view_COUNT]
    final_delta: np.ndarray           # [B, n_pools]
    final_x: np.ndarray               # [B, n_internal]
    final_cycles: np.ndarray          # [B, n_cycles]
    final_extents: np.ndarray | None  # [B, n_reactions] or None
    final_heat: np.ndarray            # [B, 3]
    final_low: np.ndarray             # [B]
    events: list[np.ndarray] | None   # list of [nmarks_b, event_COUNT] or None
    proposed: np.ndarray              # [B, n_issues + 1, n_shafts]
    applied: np.ndarray               # [B, n_issues + 1, n_shafts]
    frames_low: np.ndarray            # [B, 2*n_issues + 1]
    frames_view: np.ndarray | None
    frames_delta: np.ndarray | None
    frames_x: np.ndarray | None
    frames_cycles: np.ndarray | None
    frames_extents: np.ndarray | None
    err_codes: np.ndarray             # [B]
    timings_ms: dict[str, float]


def _concat_results(parts: list[BatchResult], *, parallel_wall: bool = False) -> BatchResult:
    if len(parts) == 1:
        return parts[0]

    def cat_opt(getter):
        vals = [getter(p) for p in parts]
        return None if vals[0] is None else np.concatenate(vals, axis=0)

    all_events: list[np.ndarray] | None
    if parts[0].events is None:
        all_events = None
    else:
        all_events = []
        for p in parts:
            assert p.events is not None
            all_events.extend(p.events)

    timings: dict[str, float] = {}
    for k in parts[0].timings_ms:
        if parallel_wall and k == "wall_ms":
            timings[k] = float(max(p.timings_ms[k] for p in parts))
        else:
            timings[k] = float(sum(p.timings_ms[k] for p in parts))

    return BatchResult(
        final_view=np.concatenate([p.final_view for p in parts], axis=0),
        final_delta=np.concatenate([p.final_delta for p in parts], axis=0),
        final_x=np.concatenate([p.final_x for p in parts], axis=0),
        final_cycles=np.concatenate([p.final_cycles for p in parts], axis=0),
        final_extents=cat_opt(lambda p: p.final_extents),
        final_heat=np.concatenate([p.final_heat for p in parts], axis=0),
        final_low=np.concatenate([p.final_low for p in parts], axis=0),
        events=all_events,
        proposed=np.concatenate([p.proposed for p in parts], axis=0),
        applied=np.concatenate([p.applied for p in parts], axis=0),
        frames_low=np.concatenate([p.frames_low for p in parts], axis=0),
        frames_view=cat_opt(lambda p: p.frames_view),
        frames_delta=cat_opt(lambda p: p.frames_delta),
        frames_x=cat_opt(lambda p: p.frames_x),
        frames_cycles=cat_opt(lambda p: p.frames_cycles),
        frames_extents=cat_opt(lambda p: p.frames_extents),
        err_codes=np.concatenate([p.err_codes for p in parts], axis=0),
        timings_ms=timings,
    )


class FusedCudaEngine:
    """Compiled fused CUDA backend for a declarative ``FusedGraphIR``."""

    def __init__(
        self,
        ir: FusedGraphIR,
        *,
        default_world: WorldFieldParams | None = None,
        fmad: bool = True,
        maxrregcount: int | None = None,
        device_id: int = 0,
        toolchain: CudaToolchain | None = None,
        cache_dir: Path | None = None,
        auto_warp_max_batch: int = 511,
    ) -> None:
        report = ir.verify()
        if not report.ok:
            raise ValueError(f"Refusing to build CUDA engine for invalid IR: {report.errors}")
        self.ir = ir
        self.default_world = default_world or WorldFieldParams.constant_bath(18.5)
        self.fmad = bool(fmad)
        self.maxrregcount = maxrregcount
        self.device_id = int(device_id)
        self.auto_warp_max_batch = int(auto_warp_max_batch)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.tc = toolchain or find_toolchain()

        self.so_path, self.compile_s, self.build_id, self.ptxas_diagnostics = self._build()
        self.dll = ct.CDLL(str(self.so_path))
        self._bind_abi()

        n_dev = self.device_count
        if n_dev <= 0:
            raise CudaToolchainError(
                "No CUDA runtime devices visible; refusing silent CPU fallback"
            )
        if not (0 <= self.device_id < n_dev):
            raise CudaExecutionError(
                f"Requested CUDA device {self.device_id} out of range [0, {n_dev})"
            )
        self.device_info = self.get_device_info(self.device_id)

    def _build(self) -> tuple[Path, float, str, PtxasDiagnostics]:
        h = hashlib.sha256()
        h.update(self.ir.sha256.encode("utf-8"))
        h.update(
            f"|arch={self.tc.arch}|fmad={int(self.fmad)}|regs={self.maxrregcount}|{self.tc.nvcc_version}".encode("utf-8")
        )
        h.update((Path(__file__).resolve().parent / "codegen.py").read_bytes())
        for fn in sorted(KERNELS_DIR.glob("*")):
            if fn.is_file():
                h.update(fn.name.encode("utf-8"))
                h.update(fn.read_bytes())
        build_id = h.hexdigest()[:20]
        safe_name = "".join(
            ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in self.ir.name
        )
        bdir = self.cache_dir / f"fused_{safe_name}_{build_id}"
        so = bdir / "libcells_cuda_fused.so"
        ptxas_log = bdir / "ptxas.log"
        t0 = time.perf_counter()
        if not so.is_file():
            bdir.mkdir(parents=True, exist_ok=True)
            emit_graph_header(self.ir, bdir / "fused_graph.cuh")
            _, diag = self.tc.compile_shared(
                KERNELS_DIR / "swimmer_driver.cu",
                so,
                include_dirs=(bdir, KERNELS_DIR),
                fmad=self.fmad,
                maxrregcount=self.maxrregcount,
            )
        else:
            raw = ptxas_log.read_text(encoding="utf-8") if ptxas_log.is_file() else ""
            diag = parse_ptxas_log(raw)
        return so, time.perf_counter() - t0, build_id, diag

    def _bind_abi(self) -> None:
        dp = ct.POINTER(ct.c_double)
        ip = ct.POINTER(ct.c_int)
        u8p = ct.POINTER(ct.c_uint8)
        u64p = ct.POINTER(ct.c_uint64)
        llp = ct.POINTER(ct.c_longlong)

        self.dll.cells_cf_get_device_count.argtypes = []
        self.dll.cells_cf_get_device_count.restype = ct.c_int

        self.dll.cells_cf_get_device_info.argtypes = [ct.c_int, ip, ip, ip, ip, llp]
        self.dll.cells_cf_get_device_info.restype = ct.c_int

        self.dll.cells_cf_generate_tapes.argtypes = [
            ct.c_int, ct.c_int, ct.c_int, ct.c_double,
            ct.c_double, ct.c_double, ct.c_double, ct.c_double,
            ct.c_double, ct.c_double, ct.c_double, ct.c_int,
            u64p, dp, dp, dp, ip, ct.c_int, dp, dp,
        ]
        self.dll.cells_cf_generate_tapes.restype = ct.c_int

        self.dll.cells_cf_eval_rhs_batch.argtypes = [
            ct.c_int, ct.c_int, ct.c_int,
            dp, dp, dp, dp, dp,
            dp, dp, dp, ip, dp,
        ]
        self.dll.cells_cf_eval_rhs_batch.restype = ct.c_int

        self.dll.cells_cf_run_trajectories_batch.argtypes = [
            ct.c_int, ct.c_int, dp, ct.c_int, ct.c_double, ct.c_int, ct.c_int, ct.c_int,
            ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
            dp, dp, dp, dp, ip, ip, ip, ip,
            ct.c_int, dp, ip, dp, dp, dp, dp,
            ct.c_int, u64p, dp, ct.c_int,
            ct.c_int, dp, dp, dp, dp, dp, u8p, ct.c_double,
            dp, dp, dp, dp, dp, dp, dp, dp, dp,
            dp, dp, dp, dp, dp, dp, dp, ip, dp,
        ]
        self.dll.cells_cf_run_trajectories_batch.restype = ct.c_int

    @property
    def device_count(self) -> int:
        return int(self.dll.cells_cf_get_device_count())

    def get_device_info(self, device_id: int | None = None) -> CudaDeviceInfo:
        dev = self.device_id if device_id is None else int(device_id)
        sm_maj = ct.c_int(0)
        sm_min = ct.c_int(0)
        sm_cnt = ct.c_int(0)
        l2_b = ct.c_int(0)
        mem_b = ct.c_longlong(0)
        rc = self.dll.cells_cf_get_device_info(
            dev,
            ct.byref(sm_maj),
            ct.byref(sm_min),
            ct.byref(sm_cnt),
            ct.byref(l2_b),
            ct.byref(mem_b),
        )
        if rc != 0:
            raise CudaExecutionError(f"cells_cf_get_device_info(device={dev}) failed with rc={rc}")
        return CudaDeviceInfo(
            device_id=dev,
            sm_major=int(sm_maj.value),
            sm_minor=int(sm_min.value),
            sm_count=int(sm_cnt.value),
            l2_cache_bytes=int(l2_b.value),
            total_global_mem_bytes=int(mem_b.value),
        )

    def eval_rhs(
        self,
        x: np.ndarray,
        delta: np.ndarray,
        g_uM: np.ndarray,
        directions: np.ndarray,
        noise: np.ndarray,
        *,
        kernel_mode: int | str = "auto",
        device_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Evaluate single-step coupled chemical-physical RHS across B states on GPU."""
        x = np.ascontiguousarray(x, dtype=np.float64)
        delta = np.ascontiguousarray(delta, dtype=np.float64)
        g_uM = np.ascontiguousarray(g_uM, dtype=np.float64)
        directions = np.ascontiguousarray(directions, dtype=np.float64)
        noise = np.ascontiguousarray(noise, dtype=np.float64)
        B = int(x.shape[0])
        if x.shape != (B, self.ir.n_internal) or delta.shape != (B, self.ir.n_pools):
            raise ValueError("Input x or delta shape mismatch against FusedGraphIR dimensions")
        if g_uM.shape != (B,) or directions.shape != (B, self.ir.n_shafts) or noise.shape != (B,):
            raise ValueError("Input g_uM, directions, or noise shape mismatch")

        km = resolve_kernel_mode(B, kernel_mode, auto_warp_max_batch=self.auto_warp_max_batch)
        dev = self.device_id if device_id is None else int(device_id)
        out_deriv = np.empty((B, self.ir.n_internal + self.ir.n_pools), dtype=np.float64)
        out_rates = np.empty((B, self.ir.n_reactions + self.ir.n_cycles), dtype=np.float64)
        out_extras = np.empty((B, 13), dtype=np.float64)
        status = np.empty(B, dtype=np.int32)
        kern_ms = ct.c_double(0.0)
        rc = self.dll.cells_cf_eval_rhs_batch(
            dev,
            B,
            km,
            _ptr(x),
            _ptr(delta),
            _ptr(g_uM),
            _ptr(directions),
            _ptr(noise),
            _ptr(out_deriv),
            _ptr(out_rates),
            _ptr(out_extras),
            _ptr(status, ct.c_int),
            ct.byref(kern_ms),
        )
        if rc != 0:
            raise CudaExecutionError(f"cells_cf_eval_rhs_batch failed with rc={rc}")
        return out_deriv, out_rates, out_extras, status, float(kern_ms.value)

    def generate_tapes_gpu(
        self,
        keys: Sequence[int] | np.ndarray,
        seconds: float,
        tape_spec: PhiloxTapeSpec | None = None,
        *,
        device_id: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray, float]:
        """Generate deterministic Philox-4x32-10 headings, marks, kicks, and noise on GPU."""
        if tape_spec is None:
            tape_spec = PhiloxTapeSpec()
        keys_arr = np.ascontiguousarray(keys, dtype=np.uint64)
        B = int(keys_arr.shape[0])
        if B <= 0:
            raise ValueError("keys must be non-empty")
        n_issues = int(round(float(seconds) / tape_spec.issue_dt_s))
        horizon = n_issues * tape_spec.issue_dt_s
        dev = self.device_id if device_id is None else int(device_id)

        headings = np.empty((B, 3), dtype=np.float64)
        kicks = np.empty((B, n_issues), dtype=np.float64)
        noise = np.empty((B, n_issues + 1), dtype=np.float64)
        offsets = np.empty(B + 1, dtype=np.int32)
        ms1 = ct.c_double(0.0)

        # Pass 1: count marks + generate headings/kicks/noise
        rc = self.dll.cells_cf_generate_tapes(
            dev,
            B,
            n_issues,
            horizon,
            tape_spec.bound_rate_s,
            tape_spec.mean_cw_duration_s,
            tape_spec.mean_turn_angle_rad,
            tape_spec.turn_angle_spread_rad,
            tape_spec.noise_sigma,
            tape_spec.noise_tau_s,
            tape_spec.issue_dt_s,
            tape_spec.max_marks_per_shaft,
            _ptr(keys_arr, ct.c_uint64),
            _ptr(headings),
            _ptr(kicks),
            _ptr(noise),
            _ptr(offsets, ct.c_int),
            0,
            None,
            ct.byref(ms1),
        )
        if rc != 0:
            raise CudaExecutionError(f"cells_cf_generate_tapes (pass 1) failed with rc={rc}")

        total_marks = int(offsets[B])
        marks_flat = np.empty((max(total_marks, 1), 7), dtype=np.float64)
        ms2 = ct.c_double(0.0)
        if total_marks > 0:
            rc = self.dll.cells_cf_generate_tapes(
                dev,
                B,
                n_issues,
                horizon,
                tape_spec.bound_rate_s,
                tape_spec.mean_cw_duration_s,
                tape_spec.mean_turn_angle_rad,
                tape_spec.turn_angle_spread_rad,
                tape_spec.noise_sigma,
                tape_spec.noise_tau_s,
                tape_spec.issue_dt_s,
                tape_spec.max_marks_per_shaft,
                _ptr(keys_arr, ct.c_uint64),
                None,
                None,
                None,
                _ptr(offsets, ct.c_int),
                total_marks,
                _ptr(marks_flat),
                ct.byref(ms2),
            )
            if rc != 0:
                raise CudaExecutionError(f"cells_cf_generate_tapes (pass 2) failed with rc={rc}")

        marks_list = [
            marks_flat[int(offsets[b]) : int(offsets[b + 1])].copy()
            for b in range(B)
        ]
        return headings, marks_list, kicks, noise, float(ms1.value + ms2.value)

    def run_trajectories(
        self,
        *,
        keys: Sequence[int] | np.ndarray,
        signs: Sequence[int] | np.ndarray,
        policies: Sequence[int | str | PolicyMode] | np.ndarray,
        world: WorldFieldParams | None = None,
        seconds: float = 25.0,
        physics: int = 1,
        bath: int = 1,
        chemistry: int = 2,
        bath_uM: np.ndarray | float = 18.5,
        seed_x: np.ndarray | None = None,
        seed_delta: np.ndarray | None = None,
        imposed: np.ndarray | None = None,
        levels: np.ndarray | None = None,
        chebyshev_tables: Sequence[ChebyshevPolicyTable] | None = None,
        table_ids: Sequence[int] | np.ndarray | None = None,
        precomputed_tapes: (
            tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray] | None
        ) = None,
        tape_spec: PhiloxTapeSpec | None = None,
        record_events: bool = True,
        kernel_mode: int | str = "auto",
        track_extents: bool = False,
        exact_log: bool = False,
        issues_per_node: int = 0,
        use_cuda_graph: bool = True,
        threads_per_block: int = 64,
        record_frames: bool = False,
        max_batch_chunk: int | None = None,
        device_id: int | None = None,
    ) -> BatchResult:
        """Run a batch of B independent coupled trajectories on GPU."""
        if physics <= 0 or bath <= 0 or chemistry <= 0 or (4 * physics) % bath != 0:
            raise ValueError(
                f"Invalid refinement clocks: physics={physics}, bath={bath}, chemistry={chemistry}"
            )

        keys_arr = np.ascontiguousarray(keys, dtype=np.uint64)
        B = int(keys_arr.shape[0])
        if B <= 0:
            raise ValueError("Batch size B must be positive")

        signs_arr = np.ascontiguousarray(signs, dtype=np.int32)
        if signs_arr.shape != (B,):
            raise ValueError(f"signs length {signs_arr.shape} != B ({B})")

        pol_arr = np.ascontiguousarray(
            [int(parse_policy_mode(p)) for p in policies], dtype=np.int32
        )
        if pol_arr.shape != (B,):
            raise ValueError(f"policies length {pol_arr.shape} != B ({B})")

        wspec = self.default_world if world is None else world
        world_arr = np.ascontiguousarray(wspec.to_c_array(), dtype=np.float64)
        dev = self.device_id if device_id is None else int(device_id)
        km = resolve_kernel_mode(B, kernel_mode, auto_warp_max_batch=self.auto_warp_max_batch)

        # L2-aware batch chunking for huge ensembles in thread-per-cell mode
        l2_bytes = self.device_info.l2_cache_bytes or self.tc.arch_profile.l2_cache_bytes
        if max_batch_chunk is None:
            if km == 0 and precomputed_tapes is None:
                chunk_plan = plan_l2_batch_chunk(
                    self.ir.n_internal,
                    self.ir.n_ports,
                    self.ir.n_pools,
                    self.ir.n_cycles,
                    self.ir.n_reactions,
                    self.ir.n_shafts,
                    B,
                    l2_cache_bytes=l2_bytes,
                    track_extents=track_extents,
                )
                eff_chunk = chunk_plan.chunk_size
            else:
                eff_chunk = 0
        else:
            eff_chunk = int(max_batch_chunk)

        if eff_chunk > 0 and B > eff_chunk:
            bath_full = (
                np.full(B, float(bath_uM), dtype=np.float64)
                if np.ndim(bath_uM) == 0
                else np.ascontiguousarray(bath_uM, dtype=np.float64)
            )
            tids_full = (
                np.ascontiguousarray(table_ids, dtype=np.int32)
                if table_ids is not None
                else None
            )
            parts: list[BatchResult] = []
            for s0 in range(0, B, eff_chunk):
                s1 = min(s0 + eff_chunk, B)
                sub_tapes = None
                if precomputed_tapes is not None:
                    h_all, m_all, k_all, n_all = precomputed_tapes
                    sub_tapes = (h_all[s0:s1], m_all[s0:s1], k_all[s0:s1], n_all[s0:s1])
                parts.append(
                    self.run_trajectories(
                        keys=keys_arr[s0:s1],
                        signs=signs_arr[s0:s1],
                        policies=pol_arr[s0:s1],
                        world=wspec,
                        seconds=seconds,
                        physics=physics,
                        bath=bath,
                        chemistry=chemistry,
                        bath_uM=bath_full[s0:s1],
                        seed_x=seed_x,
                        seed_delta=seed_delta,
                        imposed=imposed[s0:s1] if imposed is not None else None,
                        levels=levels[s0:s1] if levels is not None else None,
                        chebyshev_tables=chebyshev_tables,
                        table_ids=tids_full[s0:s1] if tids_full is not None else None,
                        precomputed_tapes=sub_tapes,
                        tape_spec=tape_spec,
                        record_events=record_events,
                        kernel_mode=km,
                        track_extents=track_extents,
                        exact_log=exact_log,
                        issues_per_node=issues_per_node,
                        use_cuda_graph=use_cuda_graph,
                        threads_per_block=threads_per_block,
                        record_frames=record_frames,
                        max_batch_chunk=0,
                        device_id=dev,
                    )
                )
            return _concat_results(parts, parallel_wall=False)

        if np.ndim(bath_uM) == 0:
            bath_arr = np.full(B, float(bath_uM), dtype=np.float64)
        else:
            bath_arr = np.ascontiguousarray(bath_uM, dtype=np.float64)

        sx = (
            self.ir.signal0.copy()
            if seed_x is None
            else np.ascontiguousarray(seed_x, dtype=np.float64)
        )
        sd = (
            self.ir.start_delta.copy()
            if seed_delta is None
            else np.ascontiguousarray(seed_delta, dtype=np.float64)
        )
        if sx.shape != (self.ir.n_internal,) or sd.shape != (self.ir.n_pools,):
            raise ValueError("seed_x or seed_delta shape mismatch against FusedGraphIR")

        n_issues = int(round(float(seconds) / 0.0125))
        n_frames = 2 * n_issues
        step_ticks = 64 * int(physics)
        h_phys = 0.0125 / step_ticks
        exchange_ticks = 4 * int(physics) // int(bath)

        t_prep0 = time.perf_counter()
        use_gpu_philox = 0
        philox_params_arr: np.ndarray | None = None
        max_marks_per_shaft = 2048
        headings: np.ndarray | None = None
        marks_flat: np.ndarray | None = None
        offsets: np.ndarray | None = None
        kicks: np.ndarray | None = None
        noise: np.ndarray | None = None
        total_marks = 0

        if precomputed_tapes is not None:
            headings, marks_list, kicks, noise = precomputed_tapes
            headings = np.ascontiguousarray(headings, dtype=np.float64)
            kicks = np.ascontiguousarray(kicks, dtype=np.float64)
            noise = np.ascontiguousarray(noise, dtype=np.float64)
            offsets = np.zeros(B + 1, dtype=np.int32)
            for b, m_b in enumerate(marks_list):
                offsets[b + 1] = offsets[b] + len(m_b)
            total_marks = int(offsets[-1])
            marks_flat = (
                np.ascontiguousarray(np.vstack(marks_list), dtype=np.float64)
                if total_marks > 0
                else np.zeros((1, 7), dtype=np.float64)
            )
        else:
            tspec = tape_spec or PhiloxTapeSpec(
                bound_rate_s=self.ir.motor.base_entry / self.ir.motor.bias,
                n_shafts=self.ir.n_shafts,
            )
            if record_events:
                headings, marks_list, kicks, noise, _ = self.generate_tapes_gpu(
                    keys_arr, seconds, tspec, device_id=dev
                )
                offsets = np.zeros(B + 1, dtype=np.int32)
                for b, m_b in enumerate(marks_list):
                    offsets[b + 1] = offsets[b] + len(m_b)
                total_marks = int(offsets[-1])
                marks_flat = (
                    np.ascontiguousarray(np.vstack(marks_list), dtype=np.float64)
                    if total_marks > 0
                    else np.zeros((1, 7), dtype=np.float64)
                )
            else:
                # Zero host tape prep & zero H2D tape copy: generate directly in GPU VRAM!
                use_gpu_philox = 1
                max_marks_per_shaft = tspec.max_marks_per_shaft
                philox_params_arr = np.array(
                    [
                        tspec.bound_rate_s,
                        tspec.mean_cw_duration_s,
                        tspec.mean_turn_angle_rad,
                        tspec.turn_angle_spread_rad,
                        tspec.noise_sigma,
                        tspec.noise_tau_s,
                        tspec.issue_dt_s,
                    ],
                    dtype=np.float64,
                )

        if levels is not None:
            levels_arr = np.ascontiguousarray(levels, dtype=np.float64)
            has_levels = np.ones(B, dtype=np.int32)
        else:
            levels_arr = None
            has_levels = np.zeros(B, dtype=np.int32)

        imposed_arr = (
            np.ascontiguousarray(imposed, dtype=np.float64) if imposed is not None else None
        )
        if np.any(pol_arr == int(PolicyMode.IMPOSED_SCHEDULE)) and imposed_arr is None:
            raise ValueError(
                "PolicyMode.IMPOSED_SCHEDULE requires an imposed command schedule array"
            )

        n_tables = 0
        n_grid = n_nodes = n_weights = n_data = n_values = n_same = None
        n_upper = 0.0
        table_ids_arr = (
            np.ascontiguousarray(table_ids, dtype=np.int32)
            if table_ids is not None
            else np.zeros(B, dtype=np.int32)
        )
        if chebyshev_tables:
            n_tables = len(chebyshev_tables)
            n_grid = np.ascontiguousarray(chebyshev_tables[0].grid, dtype=np.float64)
            n_nodes = np.ascontiguousarray(chebyshev_tables[0].nodes, dtype=np.float64)
            n_weights = np.ascontiguousarray(chebyshev_tables[0].weights, dtype=np.float64)
            n_upper = float(chebyshev_tables[0].upper)
            n_data = np.ascontiguousarray(
                np.stack([t.data for t in chebyshev_tables], axis=0), dtype=np.float64
            )
            n_values = np.ascontiguousarray(
                np.stack([t.values for t in chebyshev_tables], axis=0), dtype=np.float64
            )
            n_same = np.ascontiguousarray(
                np.stack([t.same.astype(np.uint8) for t in chebyshev_tables], axis=0),
                dtype=np.uint8,
            )
        if np.any(pol_arr == int(PolicyMode.CHEBYSHEV_LOOKUP)) and n_tables == 0:
            raise ValueError(
                "PolicyMode.CHEBYSHEV_LOOKUP requires at least one ChebyshevPolicyTable"
            )

        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        view_width = 51 + 3 * self.ir.n_shafts
        event_width = 20 + 2 * self.ir.n_shafts
        events_flat = (
            np.full((max(total_marks, 1), event_width), np.nan, dtype=np.float64)
            if (record_events and not use_gpu_philox)
            else None
        )
        proposed = np.empty((B, n_issues + 1, self.ir.n_shafts), dtype=np.float64)
        applied = np.empty((B, n_issues + 1, self.ir.n_shafts), dtype=np.float64)
        frames_low = np.empty((B, n_frames + 1), dtype=np.float64)
        final_view = np.empty((B, view_width), dtype=np.float64)
        final_delta = np.empty((B, self.ir.n_pools), dtype=np.float64)
        final_x = np.empty((B, self.ir.n_internal), dtype=np.float64)
        final_cycles = np.empty((B, self.ir.n_cycles), dtype=np.float64)
        final_extents = (
            np.empty((B, self.ir.n_reactions), dtype=np.float64) if track_extents else None
        )
        final_heat = np.empty((B, 3), dtype=np.float64)
        final_low = np.empty(B, dtype=np.float64)
        err_codes = np.empty(B, dtype=np.int32)
        timings_arr = np.zeros(4, dtype=np.float64)

        if record_frames:
            frames_view = np.empty((B, n_frames + 1, view_width), dtype=np.float64)
            frames_delta = np.empty((B, n_frames + 1, self.ir.n_pools), dtype=np.float64)
            frames_x = np.empty((B, n_frames + 1, self.ir.n_internal), dtype=np.float64)
            frames_cycles = np.empty((B, n_frames + 1, self.ir.n_cycles), dtype=np.float64)
            frames_extents = (
                np.empty((B, n_frames + 1, self.ir.n_reactions), dtype=np.float64)
                if track_extents
                else None
            )
        else:
            frames_view = frames_delta = frames_x = frames_cycles = frames_extents = None

        fast_log = 0 if exact_log else 1
        t_wall0 = time.perf_counter()
        rc = self.dll.cells_cf_run_trajectories_batch(
            dev,
            B,
            _ptr(world_arr),
            n_issues,
            h_phys,
            step_ticks,
            exchange_ticks,
            int(chemistry),
            km,
            int(track_extents),
            fast_log,
            int(issues_per_node),
            int(use_cuda_graph),
            int(threads_per_block),
            int(record_frames),
            _ptr(sx),
            _ptr(sd),
            _ptr(headings),
            _ptr(bath_arr),
            _ptr(signs_arr, ct.c_int),
            _ptr(pol_arr, ct.c_int),
            _ptr(table_ids_arr, ct.c_int),
            _ptr(has_levels, ct.c_int),
            total_marks,
            _ptr(marks_flat),
            _ptr(offsets, ct.c_int),
            _ptr(kicks),
            _ptr(noise),
            _ptr(imposed_arr),
            _ptr(levels_arr),
            use_gpu_philox,
            _ptr(keys_arr if use_gpu_philox else None, ct.c_uint64),
            _ptr(philox_params_arr),
            int(max_marks_per_shaft),
            n_tables,
            _ptr(n_grid),
            _ptr(n_nodes),
            _ptr(n_weights),
            _ptr(n_data),
            _ptr(n_values),
            _ptr(n_same, ct.c_uint8),
            float(n_upper),
            _ptr(events_flat),
            _ptr(proposed),
            _ptr(applied),
            _ptr(frames_view),
            _ptr(frames_low),
            _ptr(frames_delta),
            _ptr(frames_x),
            _ptr(frames_cycles),
            _ptr(frames_extents),
            _ptr(final_view),
            _ptr(final_delta),
            _ptr(final_x),
            _ptr(final_cycles),
            _ptr(final_extents),
            _ptr(final_heat),
            _ptr(final_low),
            _ptr(err_codes, ct.c_int),
            _ptr(timings_arr),
        )
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0
        if rc != 0:
            raise CudaExecutionError(f"cells_cf_run_trajectories_batch failed with rc={rc}")
        if np.any(err_codes != 0):
            bad = np.flatnonzero(err_codes != 0)
            pairs = list(zip(bad.tolist(), err_codes[bad].tolist(), strict=True))[:10]
            raise CudaExecutionError(f"GPU cell integration error codes: {pairs}")

        events_per_cell: list[np.ndarray] | None = None
        if events_flat is not None and offsets is not None:
            events_per_cell = [
                events_flat[int(offsets[b]) : int(offsets[b + 1])].copy()
                for b in range(B)
            ]

        return BatchResult(
            final_view=final_view,
            final_delta=final_delta,
            final_x=final_x,
            final_cycles=final_cycles,
            final_extents=final_extents,
            final_heat=final_heat,
            final_low=final_low,
            events=events_per_cell,
            proposed=proposed,
            applied=applied,
            frames_low=frames_low,
            frames_view=frames_view,
            frames_delta=frames_delta,
            frames_x=frames_x,
            frames_cycles=frames_cycles,
            frames_extents=frames_extents,
            err_codes=err_codes,
            timings_ms={
                "prep_ms": prep_ms,
                "h2d_ms": float(timings_arr[0]),
                "capture_ms": float(timings_arr[1]),
                "kernel_ms": float(timings_arr[2]),
                "d2h_ms": float(timings_arr[3]),
                "wall_ms": wall_ms,
            },
        )

    def calibrate_chebyshev_tables(
        self,
        keys: Sequence[int] | np.ndarray,
        *,
        seconds: float = 25.0,
        grid: Sequence[float] | None = None,
        upper: float | None = None,
        seed_x: np.ndarray | None = None,
        seed_delta: np.ndarray | None = None,
        tape_spec: PhiloxTapeSpec | None = None,
        precomputed_key_tapes: (
            dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None
        ) = None,
        kernel_mode: int | str = "auto",
        exact_log: bool = False,
        use_cuda_graph: bool = True,
        issues_per_node: int = 0,
        device_id: int | None = None,
    ) -> tuple[list[ChebyshevPolicyTable], BatchResult]:
        """Calibrate K x 16-knot Chebyshev policy tables in ONE batched GPU launch."""
        keys_list = [int(k) for k in keys]
        g_tuple = build_chebyshev_grid() if grid is None else tuple(float(x) for x in grid)
        n_g = len(g_tuple)
        flat_keys: list[int] = []
        flat_bath: list[float] = []
        for k in keys_list:
            flat_keys.extend([k] * n_g)
            flat_bath.extend(g_tuple)

        precomputed_tapes = None
        if precomputed_key_tapes is not None:
            headings = np.empty((len(flat_keys), 3), dtype=np.float64)
            marks_list: list[np.ndarray] = []
            first = next(iter(precomputed_key_tapes.values()))
            kicks = np.empty((len(flat_keys), first[2].shape[0]), dtype=np.float64)
            noise = np.empty((len(flat_keys), first[3].shape[0]), dtype=np.float64)
            for idx, k in enumerate(flat_keys):
                h_k, m_k, az_k, ns_k = precomputed_key_tapes[k]
                headings[idx] = h_k
                marks_list.append(m_k)
                kicks[idx] = az_k
                noise[idx] = ns_k
            precomputed_tapes = (headings, marks_list, kicks, noise)

        res = self.run_trajectories(
            keys=flat_keys,
            signs=[0] * len(flat_keys),
            policies=[PolicyMode.CLOSED_LOOP] * len(flat_keys),
            seconds=seconds,
            bath_uM=np.array(flat_bath, dtype=np.float64),
            seed_x=seed_x,
            seed_delta=seed_delta,
            precomputed_tapes=precomputed_tapes,
            tape_spec=tape_spec,
            record_events=False,
            kernel_mode=kernel_mode,
            track_extents=False,
            exact_log=exact_log,
            use_cuda_graph=use_cuda_graph,
            issues_per_node=issues_per_node,
            device_id=device_id,
        )
        bound = (self.ir.motor.base_entry / self.ir.motor.bias) if upper is None else float(upper)
        tables: list[ChebyshevPolicyTable] = []
        for ki in range(len(keys_list)):
            base = ki * n_g
            samples = {g_tuple[gi]: res.proposed[base + gi] for gi in range(n_g)}
            tables.append(ChebyshevPolicyTable.from_samples(samples, bound, grid=g_tuple))
        return tables, res


class MultiGpuFusedEngine:
    """Shard large ensembles linearly across visible CUDA GPUs (e.g., 4x GH200 nodes)."""

    def __init__(
        self,
        ir: FusedGraphIR,
        *,
        devices: Sequence[int] | None = None,
        allow_duplicate_devices: bool = False,
        default_world: WorldFieldParams | None = None,
        fmad: bool = True,
        maxrregcount: int | None = None,
        toolchain: CudaToolchain | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.primary = FusedCudaEngine(
            ir,
            default_world=default_world,
            fmad=fmad,
            maxrregcount=maxrregcount,
            device_id=0,
            toolchain=toolchain,
            cache_dir=cache_dir,
        )
        n_dev = self.primary.device_count
        if devices is None:
            self.devices = tuple(range(max(1, n_dev)))
        else:
            dev_t = tuple(int(d) for d in devices)
            if not dev_t:
                raise ValueError("devices must be non-empty")
            if not allow_duplicate_devices and len(set(dev_t)) != len(dev_t):
                raise ValueError(
                    f"Duplicate device IDs in {dev_t}; set allow_duplicate_devices=True for testing"
                )
            for d in dev_t:
                if not (0 <= d < n_dev):
                    raise CudaExecutionError(f"Requested CUDA device {d} out of range [0, {n_dev})")
            self.devices = dev_t

    def run_trajectories(
        self,
        *,
        keys: Sequence[int] | np.ndarray,
        signs: Sequence[int] | np.ndarray,
        policies: Sequence[int | str | PolicyMode] | np.ndarray,
        bath_uM: np.ndarray | float = 18.5,
        imposed: np.ndarray | None = None,
        levels: np.ndarray | None = None,
        table_ids: Sequence[int] | np.ndarray | None = None,
        precomputed_tapes: (
            tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray] | None
        ) = None,
        **kwargs,
    ) -> BatchResult:
        """Shard a batch deterministically across ``self.devices`` via ``cudaSetDevice``."""
        keys_arr = np.ascontiguousarray(keys, dtype=np.uint64)
        B = int(keys_arr.shape[0])
        shards = plan_device_shards(B, self.devices)
        if len(shards) == 1:
            return self.primary.run_trajectories(
                keys=keys_arr,
                signs=signs,
                policies=policies,
                bath_uM=bath_uM,
                imposed=imposed,
                levels=levels,
                table_ids=table_ids,
                precomputed_tapes=precomputed_tapes,
                device_id=shards[0].device_id,
                **kwargs,
            )

        signs_arr = np.ascontiguousarray(signs, dtype=np.int32)
        pol_arr = np.ascontiguousarray(
            [int(parse_policy_mode(p)) for p in policies], dtype=np.int32
        )
        bath_arr = (
            np.full(B, float(bath_uM), dtype=np.float64)
            if np.ndim(bath_uM) == 0
            else np.ascontiguousarray(bath_uM, dtype=np.float64)
        )
        tids_arr = (
            np.ascontiguousarray(table_ids, dtype=np.int32) if table_ids is not None else None
        )

        def _worker(shard) -> BatchResult:
            s0, s1 = shard.start, shard.stop
            sub_tapes = None
            if precomputed_tapes is not None:
                h_all, m_all, k_all, n_all = precomputed_tapes
                sub_tapes = (h_all[s0:s1], m_all[s0:s1], k_all[s0:s1], n_all[s0:s1])
            return self.primary.run_trajectories(
                keys=keys_arr[s0:s1],
                signs=signs_arr[s0:s1],
                policies=pol_arr[s0:s1],
                bath_uM=bath_arr[s0:s1],
                imposed=imposed[s0:s1] if imposed is not None else None,
                levels=levels[s0:s1] if levels is not None else None,
                table_ids=tids_arr[s0:s1] if tids_arr is not None else None,
                precomputed_tapes=sub_tapes,
                device_id=shard.device_id,
                **kwargs,
            )

        with ThreadPoolExecutor(max_workers=len(shards)) as pool:
            futs = [pool.submit(_worker, sh) for sh in shards]
            parts = [f.result() for f in futs]
        return _concat_results(parts, parallel_wall=True)

    def calibrate_chebyshev_tables(
        self,
        keys: Sequence[int] | np.ndarray,
        *,
        seconds: float = 25.0,
        grid: Sequence[float] | None = None,
        upper: float | None = None,
        seed_x: np.ndarray | None = None,
        seed_delta: np.ndarray | None = None,
        tape_spec: PhiloxTapeSpec | None = None,
        kernel_mode: int | str = "auto",
        exact_log: bool = False,
        use_cuda_graph: bool = True,
        issues_per_node: int = 0,
    ) -> tuple[list[ChebyshevPolicyTable], BatchResult]:
        """Calibrate K x 16-knot Chebyshev tables sharded linearly across ``self.devices``."""
        keys_list = [int(k) for k in keys]
        g_tuple = build_chebyshev_grid() if grid is None else tuple(float(x) for x in grid)
        n_g = len(g_tuple)
        flat_keys: list[int] = []
        flat_bath: list[float] = []
        for k in keys_list:
            flat_keys.extend([k] * n_g)
            flat_bath.extend(g_tuple)
        res = self.run_trajectories(
            keys=flat_keys,
            signs=[0] * len(flat_keys),
            policies=[PolicyMode.CLOSED_LOOP] * len(flat_keys),
            seconds=seconds,
            bath_uM=np.array(flat_bath, dtype=np.float64),
            seed_x=seed_x,
            seed_delta=seed_delta,
            tape_spec=tape_spec,
            record_events=False,
            kernel_mode=kernel_mode,
            track_extents=False,
            exact_log=exact_log,
            use_cuda_graph=use_cuda_graph,
            issues_per_node=issues_per_node,
        )
        bound = (
            (self.primary.ir.motor.base_entry / self.primary.ir.motor.bias)
            if upper is None
            else float(upper)
        )
        tables: list[ChebyshevPolicyTable] = []
        for ki in range(len(keys_list)):
            base = ki * n_g
            samples = {g_tuple[gi]: res.proposed[base + gi] for gi in range(n_g)}
            tables.append(ChebyshevPolicyTable.from_samples(samples, bound, grid=g_tuple))
        return tables, res
