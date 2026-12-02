"""Self-contained synthetic fixture builder for judge self-tests T1-T21.

Uses exact v3 world parameters from ``validation/rotary_load_v3/spec/worlds.json``
and pure Python standard library >= 80-digit Decimal arithmetic. Zero imports from ``cells``.
"""

from __future__ import annotations

import bisect
import copy
import json
import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from .math_v3 import (
    CALC_PREC,
    CEILING_CONSTANTS,
    E_CHARGE_STR,
    FARADAY,
    K_B_STR,
    N_A_STR,
    N_F,
    N_F_STR,
    compute_arm4_state_root,
    compute_e_j,
    compute_held_drive_e_gap,
    compute_rate_error_coeffs,
    dec_from_float,
    exact_step_count,
    expected_series_for_world,
    held_drive_segment_rates,
    merged_schedule_segments,
    segment_for_time,
    segment_overlap,
    solve_root_decimal,
    structural_class,
    world_gamma_rad,
    world_kbt_pnnm,
    world_theta_step,
)
from .schema import (
    EMPTY_FILE_SHA256,
    ENGINE_CONSTANTS_KIND,
    EXPECTED_UNITS_V3,
    FLOOR_LEDGERS,
    INPUTS_SCHEMA_V3,
    REFERENCE_KIND_V3,
    REGISTERED_STRINGS_KIND_V3,
    TABLE_KIND_V3,
    expected_echo_block,
    sha256_bytes,
    sha256_file,
    strict_load_json,
)

WORLDS_JSON_PATH = Path(__file__).resolve().parent.parent / "spec" / "worlds.json"
FAKE_REV = "cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8"


def fmt_dec(x: Decimal, digits: int = 42) -> str:
    """Format Decimal to 42 significant digits (or '0' for exact zero)."""
    if x == 0:
        return "0"
    with localcontext() as ctx:
        ctx.prec = digits
        return str(+x)


def sample_poisson_exact(mu: float, count: int, seed: int) -> list[int]:
    """Draw ``count`` exact i.i.d. Poisson(mu) variates via exact CDF + bisect."""
    rng = random.Random(seed)
    k_max = max(30, int(mu + 12.0 * math.sqrt(max(mu, 1.0)) + 25))
    log_mu = math.log(mu)
    cdf: list[float] = []
    acc = 0.0
    for k in range(k_max + 1):
        p = math.exp(-mu + k * log_mu - math.lgamma(k + 1))
        acc += p
        cdf.append(acc)
    # Normalize tail to 1.0 so bisect always stays in range
    cdf[-1] = 1.0
    return [bisect.bisect_left(cdf, rng.random()) for _ in range(count)]


def _solve_held_world_segments(wblk: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute exact >= 80-digit Decimal case segments for an Arms 3/5 world."""
    segs = merged_schedule_segments(wblk["torque_pN_nm"], wblk["lock"], wblk["end_s"])
    turned = bool(wblk["rotor"]["turned"])
    gamma = world_gamma_rad(wblk["rotor"]["drag"])

    out_segs: list[dict[str, Any]] = []
    with localcontext() as ctx:
        ctx.prec = CALC_PREC + 10
        if not turned:
            for seg in segs:
                tau = dec_from_float(seg["torque"])
                om = tau / gamma if tau != 0 else Decimal(0)
                out_segs.append(
                    {
                        "from_s": seg["from_s"],
                        "to_s": seg["to_s"],
                        "j_star": None,
                        "j_free": None,
                        "j_plus": None,
                        "j_minus": None,
                        "f_prime": None,
                        "e_bar": None,
                        "omega": fmt_dec(om),
                        "w": None,
                        "X": None,
                        "rate_error": None,
                    }
                )
            return out_segs

        pop = wblk["population"]
        ion = wblk["ion"]
        nr = Decimal(int(wblk["rotor"]["count"]))
        kbt = world_kbt_pnnm(wblk["temperature_K"])
        theta = world_theta_step(int(pop["steps_per_turn"]))
        kappa = dec_from_float(pop["capacity_fmol_s"])
        lam = dec_from_float(pop["load_share"])
        c_p = dec_from_float(ion["start_mM"]["P"])
        c_n = dec_from_float(ion["start_mM"]["N"])
        x_val = (c_n / c_p).ln()
        b_plus = kappa * c_p * N_F / nr
        b_minus = kappa * c_n * N_F / nr
        r = (theta * theta * gamma) / kbt

        for seg in segs:
            tau = dec_from_float(seg["torque"])
            w0 = -(theta * tau) / kbt
            sol = solve_root_decimal(b_plus, b_minus, r, w0, lam)
            e_bar = compute_e_j(
                abs(sol["j_free"]) * sol["f_prime"],
                abs(sol["j_star"]),
                sol["j_plus"],
                sol["j_minus"],
                CEILING_CONSTANTS,
            )
            cseg_raw = {
                "from_s": seg["from_s"],
                "to_s": seg["to_s"],
                "j_star": fmt_dec(sol["j_star"]),
                "j_free": fmt_dec(sol["j_free"]),
                "j_plus": fmt_dec(sol["j_plus"]),
                "j_minus": fmt_dec(sol["j_minus"]),
                "f_prime": fmt_dec(sol["f_prime"]),
                "e_bar": fmt_dec(e_bar),
                "omega": fmt_dec(theta * sol["j_star"]),
                "w": fmt_dec(sol["w_star"]),
                "X": fmt_dec(x_val + sol["w_star"]),
            }
            coeffs = compute_rate_error_coeffs(wblk, seg["torque"], cseg_raw)
            cseg_raw["rate_error"] = {
                sname: {ck: fmt_dec(cv[0]) for ck, cv in cmap.items()}
                for sname, cmap in coeffs.items()
            }
            out_segs.append(cseg_raw)
    return out_segs


def _build_held_world_ref(wblk: dict[str, Any], arm: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exact C0-valid worlds[w] and cases[w] for an Arms 3 or 5 world."""
    case_segs = _solve_held_world_segments(wblk)
    segs = merged_schedule_segments(wblk["torque_pN_nm"], wblk["lock"], wblk["end_s"])
    seg_rates = [
        held_drive_segment_rates(wblk, seg["torque"], cseg)
        for seg, cseg in zip(segs, case_segs, strict=True)
    ]
    times = [float(t) for t in wblk["outputs_s"]]
    req_series = expected_series_for_world(wblk, arm)

    series_out: dict[str, dict[str, list[str]]] = {}
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        for sname in req_series:
            cls_l: list[str] = []
            val_l: list[str] = []
            acc_l: list[str] = []
            sc_l: list[str] = []
            for t_val in times:
                cls = structural_class(wblk, arm, sname, t_val)
                cls_l.append(cls)
                if cls == "E":
                    val_l.append("0")
                    acc_l.append("0")
                    sc_l.append("0")
                    continue
                if sname == "cycle_one_way_gap_relative":
                    val_l.append("0")
                    acc_l.append("0")
                    sc_l.append("1")
                    continue
                if sname == "omega":
                    seg = segment_for_time(segs, t_val)
                    v = seg_rates[seg["index"]]["omega"]
                    sc = abs(v)
                else:
                    v = Decimal(0)
                    sc = Decimal(0)
                    for seg, rates in zip(segs, seg_rates, strict=True):
                        dt_k = segment_overlap(seg, t_val)
                        if dt_k > 0:
                            v += rates[sname] * dt_k
                            sc += abs(rates[sname]) * dt_k
                val_l.append(fmt_dec(v))
                sc_l.append(fmt_dec(sc))
                acc_l.append(fmt_dec(Decimal("1e-40") * sc, digits=6))
            series_out[sname] = {
                "class": cls_l,
                "value": val_l,
                "accuracy": acc_l,
                "scale": sc_l,
            }

    return (
        {"times_s": times, "series": series_out},
        {"segments": case_segs, "max": None, "max_state": None, "start": None},
    )


def _build_arm4_world_ref(wblk: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exact C0-valid Arm 4 reference for ``W4a`` using high-order RK4 in Decimal."""
    times = [float(t) for t in wblk["outputs_s"]]
    segs = merged_schedule_segments(wblk["torque_pN_nm"], wblk["lock"], wblk["end_s"])
    ion = wblk["ion"]
    mem = wblk["membrane"]
    pop = wblk["population"]
    rot = wblk["rotor"]

    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        vp = dec_from_float(ion["volumes_pL"]["P"])
        vn = dec_from_float(ion["volumes_pL"]["N"])
        cp0 = dec_from_float(ion["start_mM"]["P"])
        cn0 = dec_from_float(ion["start_mM"]["N"])
        np0 = vp * cp0
        nn0 = vn * cn0
        z = dec_from_float(ion["valence"])
        c_cap = dec_from_float(mem["capacitance_pF"])
        v0 = dec_from_float(mem["start_voltage_mV"])
        nr = Decimal(int(rot["count"]))
        theta_step = world_theta_step(int(pop["steps_per_turn"]))
        gamma = world_gamma_rad(rot["drag"])
        kbt = world_kbt_pnnm(wblk["temperature_K"])
        nr_over_nf = nr / N_F
        pnnm_to_pj = Decimal("1e-9")

        # Integrate state (m, D, W_x, W_p, Q_k, n_plus, n_minus) smoothly via RK4.
        def rhs(m_val: Decimal, seg: dict[str, Any]) -> tuple[Decimal, ...]:
            if seg["lock"] == 1:
                return (Decimal(0),) * 7
            root = compute_arm4_state_root(wblk, m_val, seg["torque"])
            j_s = root["j_signed"]
            om = root["omega"]
            tau_x = dec_from_float(seg["torque"])
            w_st = root["w0"] + root["r"] * j_s
            x_ld = root["x"] + w_st
            return (
                j_s * nr_over_nf,  # dm/dt
                nr * gamma * om * om * pnnm_to_pj,  # dD/dt
                nr * tau_x * om * pnnm_to_pj,  # dWx/dt
                nr * kbt * j_s * w_st * pnnm_to_pj,  # dWp/dt
                -nr * kbt * j_s * x_ld * pnnm_to_pj,  # dQk/dt
                root["j_plus"] * nr_over_nf,  # dn+/dt
                root["j_minus"] * nr_over_nf,  # dn-/dt
            )

        state = (Decimal(0),) * 7
        traj_m: list[Decimal] = [Decimal(0)]
        traj_acc: list[tuple[Decimal, ...]] = [state]

        for t0, t1 in zip(times[:-1], times[1:], strict=False):
            seg = segment_for_time(segs, t0)
            n_sub = 4
            dt = (dec_from_float(t1) - dec_from_float(t0)) / Decimal(n_sub)
            for _ in range(n_sub):
                k1 = rhs(state[0], seg)
                k2 = rhs(state[0] + dt * k1[0] / Decimal(2), seg)
                k3 = rhs(state[0] + dt * k2[0] / Decimal(2), seg)
                k4 = rhs(state[0] + dt * k3[0], seg)
                state = tuple(
                    s + dt * (a + Decimal(2) * b + Decimal(2) * c + d) / Decimal(6)
                    for s, a, b, c, d in zip(state, k1, k2, k3, k4, strict=True)
                )
            traj_m.append(state[0])
            traj_acc.append(state)

        # Build series values at all outputs
        raw_vals: dict[str, list[Decimal]] = {s: [] for s in expected_series_for_world(wblk, 4)}
        max_track: dict[str, tuple[Decimal, Decimal, int]] = {}
        start_root = compute_arm4_state_root(wblk, Decimal(0), segs[0]["torque"])

        for i, t_val in enumerate(times):
            m_v = traj_m[i]
            _, d_v, wx_v, wp_v, qk_v, fp_v, fm_v = traj_acc[i]
            seg = segment_for_time(segs, t_val)
            raw_vals["n_P"].append(np0 - m_v)
            raw_vals["n_N"].append(nn0 + m_v)
            raw_vals["V_PN"].append(v0 - z * FARADAY * m_v / c_cap)
            raw_vals["theta"].append(theta_step * (N_F / nr) * m_v)
            raw_vals["drag_heat"].append(d_v)
            raw_vals["external_work"].append(wx_v)
            raw_vals["population_work"].append(wp_v)
            raw_vals["kinetic_heat"].append(qk_v)
            raw_vals["forward"].append(fp_v)
            raw_vals["reverse"].append(fm_v)
            raw_vals["cycle_one_way_gap_relative"].append(Decimal(0))

            if seg["lock"] == 1:
                raw_vals["omega"].append(Decimal(0))
            else:
                r_i = compute_arm4_state_root(wblk, m_v, seg["torque"])
                raw_vals["omega"].append(r_i["omega"])
                for mk in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w"):
                    cand = r_i[mk]
                    if mk not in max_track or cand > max_track[mk][0]:
                        max_track[mk] = (cand, m_v, seg["index"])

        # Also check segment endpoints under each segment's own controls (SPEC.md §6)
        time_to_idx = {Fraction(str(t)): i for i, t in enumerate(times)}
        for seg in segs:
            if seg["lock"] == 1:
                continue
            for end_frac in (seg["from_frac"], seg["to_frac"]):
                m_v = traj_m[time_to_idx[end_frac]]
                r_i = compute_arm4_state_root(wblk, m_v, seg["torque"])
                for mk in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w"):
                    cand = r_i[mk]
                    if mk not in max_track or cand > max_track[mk][0]:
                        max_track[mk] = (cand, m_v, seg["index"])

        # Build scales per v3 CRITERIA.md §1, §4
        def seg_tv(sname: str, idx: int) -> Decimal:
            t_frac = Fraction(str(times[idx]))
            knots = [seg["from_frac"] for seg in segs if seg["from_frac"] < t_frac]
            knots.append(t_frac)
            tv = Decimal(0)
            arr = raw_vals[sname]
            for k0, k1 in zip(knots[:-1], knots[1:], strict=False):
                tv += abs(arr[time_to_idx[k1]] - arr[time_to_idx[k0]])
            return tv

        series_out: dict[str, dict[str, list[str]]] = {}
        for sname in expected_series_for_world(wblk, 4):
            cls_l, val_l, acc_l, sc_l = [], [], [], []
            for i, t_val in enumerate(times):
                cls = structural_class(wblk, 4, sname, t_val)
                cls_l.append(cls)
                if cls == "E":
                    val_l.append("0")
                    acc_l.append("0")
                    sc_l.append("0")
                    continue
                if sname == "cycle_one_way_gap_relative":
                    val_l.append("0")
                    acc_l.append("0")
                    sc_l.append("1")
                    continue
                v = raw_vals[sname][i]
                tf = Fraction(str(t_val))
                if tf == 0 or sname == "omega":
                    sc = abs(v)
                elif sname == "V_PN":
                    sc = max(abs(v0), seg_tv("V_PN", i))
                elif sname in ("n_P", "n_N"):
                    max_mag = max(abs(raw_vals[sname][j]) for j in range(i + 1))
                    sc = max(max_mag, seg_tv("n_P", i))
                else:
                    sc = seg_tv(sname, i)
                acc_factor = Decimal("1e-40") if cls == "R" else Decimal("1e-35")
                val_l.append(fmt_dec(v))
                sc_l.append(fmt_dec(sc))
                acc_l.append(fmt_dec(acc_factor * sc, digits=6))
            series_out[sname] = {
                "class": cls_l,
                "value": val_l,
                "accuracy": acc_l,
                "scale": sc_l,
            }

        m_var = sum(
            abs(
                raw_vals["n_P"][time_to_idx[seg["to_frac"]]]
                - raw_vals["n_P"][time_to_idx[seg["from_frac"]]]
            )
            for seg in segs
        )
        case_out = {
            "segments": None,
            "start": {
                k: fmt_dec(start_root[k]) for k in ("j_free_fprime", "j_star", "j_plus", "j_minus")
            },
            "max": {
                **{
                    k: fmt_dec(max_track[k][0])
                    for k in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w")
                },
                "m_variation": fmt_dec(m_var),
            },
            "max_state": {
                k: {"m": fmt_dec(max_track[k][1]), "segment": max_track[k][2]}
                for k in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w")
            },
        }
    return {"times_s": times, "series": series_out}, case_out


def _build_arm6_world_ref(wblk: dict[str, Any]) -> dict[str, Any]:
    """Build exact LAWS.md §8 register expectations in 80-digit Decimal."""
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        reg = wblk["register"]
        a_d = dec_from_float(reg["drive_kBT"])
        w_d = dec_from_float(reg["load_kBT"])
        sig = dec_from_float(reg["drive_share"])
        lam = dec_from_float(reg["load_share"])
        k0 = dec_from_float(reg["rate_per_s"])
        t_end = dec_from_float(wblk["end_s"])
        m_lanes = Decimal(int(reg["lanes"]))

        kp = k0 * (sig * a_d - lam * w_d).exp()
        km = k0 * (-(Decimal(1) - sig) * a_d + (Decimal(1) - lam) * w_d).exp()
        mu_p = kp * t_end
        mu_m = km * t_end
        aff = a_d - w_d
        nm = mu_p - mu_m
        nv = mu_p + mu_m
        se = (Decimal(1) / (m_lanes * mu_p) + Decimal(1) / (m_lanes * mu_m)).sqrt()
        return {
            "mu_plus": fmt_dec(mu_p),
            "mu_minus": fmt_dec(mu_m),
            "affinity": fmt_dec(aff),
            "forward": {
                "mean": fmt_dec(mu_p),
                "var": fmt_dec(mu_p),
                "mu4": fmt_dec(mu_p + Decimal(3) * mu_p * mu_p),
            },
            "reverse": {
                "mean": fmt_dec(mu_m),
                "var": fmt_dec(mu_m),
                "mu4": fmt_dec(mu_m + Decimal(3) * mu_m * mu_m),
            },
            "net": {
                "mean": fmt_dec(nm),
                "var": fmt_dec(nv),
                "mu4": fmt_dec(nv + Decimal(3) * nv * nv),
            },
            "ratio_se": fmt_dec(se),
        }


def make_honest_entry(
    *,
    run_spec: dict[str, Any],
    world_block: dict[str, Any],
    ref_world: dict[str, Any] | None = None,
    ref_reg: dict[str, Any] | None = None,
    seed_offset: int = 0,
    restart_from_s: float | None = None,
) -> dict[str, Any]:
    """Build a valid, passing engine run table entry from a reference."""
    arm = int(run_spec["arm"])
    step_s = float(run_spec["step"]["s"]) if isinstance(run_spec.get("step"), dict) else None
    steps = exact_step_count(world_block["end_s"], step_s) if step_s is not None else None
    is_plant = run_spec.get("role") == "plant"

    if arm == 6:
        reg = world_block["register"]
        m_lanes = int(reg["lanes"])
        assert ref_reg is not None
        mu_p = float(Decimal(ref_reg["mu_plus"]))
        mu_m = float(Decimal(ref_reg["mu_minus"]))
        base_seed = int(run_spec["seed"]) + seed_offset
        fwd = sample_poisson_exact(mu_p, m_lanes, base_seed)
        rev = sample_poisson_exact(mu_m, m_lanes, base_seed + 100003)
        start = [i % 3 for i in range(m_lanes)]
        nu = [f - r for f, r in zip(fwd, rev, strict=True)]
        final = [(s + n) % 3 for s, n in zip(start, nu, strict=True)]
        with localcontext() as ctx:
            ctx.prec = CALC_PREC
            a_d = dec_from_float(reg["drive_kBT"])
            w_d = dec_from_float(reg["load_kBT"])
            diff_aw = a_d - w_d
            wk = [float(diff_aw * Decimal(n)) for n in nu]
        lanes = {
            "start": start,
            "final": final,
            "forward": fwd,
            "reverse": rev,
            "supplied_drive_hi": list(nu),
            "supplied_load_lo": list(nu),
            "supplied_drive_lo": [-n for n in nu],
            "supplied_load_hi": [-n for n in nu],
            "reservoir_work": list(wk),
            "heat": list(wk),
        }
        t_arr = [float(world_block["end_s"])]
        series: dict[str, list[float]] = {}
        ids = {
            "model": "cells.model.assembly_lineages@2",
            "solver": "",
            "kinds": [],
            "laws": ["cells.reaction.stochastic_mass_action@1"],
            "operators": [],
        }
        execution: dict[str, Any] = {"energy_check": None, "material_tolerance_fmol": None}
        checks: dict[str, Any] = {}
    else:
        assert ref_world is not None and step_s is not None
        times = [float(t) for t in ref_world["times_s"]]
        if restart_from_s is not None:
            keep = [i for i, t in enumerate(times) if t >= restart_from_s - 1e-12]
        else:
            keep = list(range(len(times)))
        t_arr = [times[i] for i in keep]
        series = {
            sn: [float(Decimal(sblk["value"][i])) for i in keep]
            for sn, sblk in ref_world["series"].items()
        }
        lanes = {}
        turned = bool(world_block["rotor"]["turned"])
        ids = {
            "model": "cells.model.resolved_pump_tissue@3",
            "solver": "cells.solver.imex_ars222_face_electromigration@1",
            "kinds": ["cells.kind.transporter@1"],
            "laws": ["cells.cycle.ion_rotary_step@1"] if turned else [],
            "operators": [],
        }
        ec = run_spec.get("energy_check")
        execution = {
            "energy_check": (
                {
                    "id": "cells.execution.step_doubled_energy@1",
                    "cap": float(ec["cap"]),
                    "other": {},
                }
                if ec is not None
                else None
            ),
            "material_tolerance_fmol": float(world_block["execution"]["material_tolerance_fmol"]),
        }
        checks = {
            "energy": {"residual": 0.0, "tolerance": 1e-12},
            "rotor_energy": {"residual": 0.0, "tolerance": 1e-12},
            "rotor_turns": {"residual": 0.0, "tolerance": 1e-12},
        }

    restart_obj = None
    if restart_from_s is not None and step_s is not None:
        restart_obj = {
            "time_s": restart_from_s,
            "step_index": exact_step_count(restart_from_s, step_s),
            "through": "two-process checkpoint test",
        }

    host_patch = None
    if is_plant:
        host_patch = {
            "id": run_spec["plant"],
            "change": run_spec.get("variant") or "plant patch",
            "sha256": sha256_bytes(f"patch-{run_spec['name']}".encode()),
        }

    rec_sha = sha256_bytes(f"record-{run_spec['name']}-{seed_offset}".encode())
    echo = copy.deepcopy(expected_echo_block(world_block, step_s))
    if run_spec.get("plant") == "P3":
        echo["population"]["slip"] = {
            "capacity_fmol_s": float(world_block["population"]["capacity_fmol_s"]) / 20.0
        }

    return {
        "status": "completed",
        "world": run_spec["world"],
        "variant": None if run_spec.get("is_retry") else run_spec.get("variant"),
        "plant": run_spec.get("plant"),
        "ids": ids,
        "step_s": step_s,
        "steps": steps,
        "seed": run_spec.get("seed"),
        "execution": execution,
        "t": t_arr,
        "series": series,
        "lanes": lanes,
        "inputs": echo,
        "definition": {"synthetic": True},
        "checks": checks,
        "restart": restart_obj,
        "host_patch": host_patch,
        "refusal": None,
        "source": {
            "engine_revision": FAKE_REV,
            "checkout_dirty": False,
            "snapshot": "/tmp/synthetic-snapshot",
            "snapshot_patch_sha256": EMPTY_FILE_SHA256,
            "python": "3.13.5",
            "numpy": "2.5.3",
            "scipy": "1.18.1",
            "jax": "0.11.1",
            "blas_threads": 1,
            "machine": "x86_64",
        },
        "record": f"records/{run_spec['name']}.json",
        "record_sha256": rec_sha,
    }


class MiniV3Suite:
    """Complete mini v3 test dataset built from real ``worlds.json`` parameters."""

    def __init__(self, root_dir: Path) -> None:
        self.root = root_dir
        self.root.mkdir(parents=True, exist_ok=True)
        full_worlds = strict_load_json(WORLDS_JSON_PATH).data

        # Select representative real v3 worlds covering every arm, class, and all 22 plants.
        selected_worlds = [
            "L1-0",
            "L2-0",
            "L2-h",
            "L3-1",
            "SR-h",
            "Z-h",
            "S",
            "H",
            "W4a",
            "T5f",
            "T5c",
            "G6a",
            "G6b",
            "G6c",
        ]
        worlds_sub: dict[str, Any] = {}
        for w in selected_worlds:
            wb = copy.deepcopy(full_worlds["worlds"][w])
            if w == "W4a":
                # Keep W4a's exact physics, lock [4.5, 5.5], torque switch 2.5, horizon 8.0,
                # on a 0.5 s output grid (17 outputs) so T1-T21 execute in < 2 seconds!
                wb["outputs_s"] = [0.5 * k for k in range(17)]
                wb["compare_s"] = [0.5 * k for k in range(1, 17)]
            worlds_sub[w] = wb

        runs_sub = [copy.deepcopy(r) for r in full_worlds["runs"] if r["world"] in worlds_sub]

        self.inputs_data: dict[str, Any] = {
            "schema": INPUTS_SCHEMA_V3,
            "draw_seed": full_worlds["draw_seed"],
            "retry": copy.deepcopy(full_worlds["retry"]),
            "worlds": worlds_sub,
            "runs": runs_sub,
        }
        self.inputs_path = self.root / "worlds.json"
        self.inputs_path.write_text(
            json.dumps(self.inputs_data, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        self.inputs_sha = sha256_file(self.inputs_path)

        # Build Engine Constants note (exact v3 filed constants)
        self.constants_data = {
            "kind": ENGINE_CONSTANTS_KIND,
            "build_revision": FAKE_REV,
            "bracket_halvings": 52,
            "c_forward": 906.0,
            "c_reverse": 966.0,
            "c_net": 973.0,
            "argument_bound": 60.0,
        }
        self.constants_path = self.root / "ENGINE-CONSTANTS-2026-12-02.json"
        self.constants_path.write_text(
            json.dumps(self.constants_data, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        self.constants_sha = sha256_file(self.constants_path)

        # Build C0-passing references for Arms 3, 4, 5, 6 and combined Arm 0 (invented)
        self.ref_dir = self.root / "references"
        self.ref_dir.mkdir(parents=True, exist_ok=True)
        self.refs: dict[int, dict[str, Any]] = {}
        self.ref_paths: dict[int, Path] = {}
        self.invented_ref_path: Path = self.ref_dir / "reference_invented.json"
        self._build_references()

        # Build registered_strings.json
        self.strings_path = self.root / "registered_strings.json"
        self._build_strings_note()

        # Build honest + passing tables in table/
        self.table_dir = self.root / "table"
        self.table_dir.mkdir(parents=True, exist_ok=True)
        self.tables: dict[int, dict[str, Any]] = {}
        self._build_base_tables()

    def _make_plant_row(
        self,
        plant: str,
        check: str,
        series: str,
        cls: str,
        world: str,
        step_s: float | None,
        time_s: float | None,
        *,
        distance: str = "100",
        expected_tolerance: str = "1",
        planted_order: str | None = None,
    ) -> dict[str, Any]:
        if cls == "E":
            return {
                "plant": plant,
                "check": check,
                "series": series,
                "class": "E",
                "world": world,
                "step_s": step_s,
                "time_s": time_s,
                "honest": "0",
                "planted": "1",
                "distance": "1",
                "expected_tolerance": "0",
                "margin": None,
                "no_margin": True,
                "expected_count": 1,
                "planted_order": None,
            }
        with localcontext() as ctx:
            ctx.prec = CALC_PREC
            ratio = Decimal(distance) / Decimal(expected_tolerance)
        return {
            "plant": plant,
            "check": check,
            "series": series,
            "class": cls,
            "world": world,
            "step_s": step_s,
            "time_s": time_s,
            "honest": "0",
            "planted": distance,
            "distance": distance,
            "expected_tolerance": expected_tolerance,
            "margin": fmt_dec(ratio),
            "no_margin": False,
            "expected_count": None,
            "planted_order": planted_order,
        }

    def _build_references(self) -> None:
        base_consts = {
            "N_A": N_A_STR,
            "k_B": K_B_STR,
            "e": E_CHARGE_STR,
            "n_f": N_F_STR,
        }
        arm_worlds: dict[int, list[str]] = {
            3: ["L1-0", "L2-0", "L2-h", "L3-1", "SR-h", "Z-h", "S", "H"],
            4: ["W4a"],
            5: ["T5f", "T5c"],
            6: ["G6a", "G6b", "G6c"],
        }

        for arm in (3, 4, 5, 6):
            worlds_ref: dict[str, Any] = {}
            cases_ref: dict[str, Any] = {}
            reg_ref: dict[str, Any] = {}
            checks: list[dict[str, Any]] = [
                {"name": "8", "residual": "0", "bound": "0", "passes": True},
                {"name": "11", "residual": "100", "bound": "10", "passes": True},
            ]
            plants: list[dict[str, Any]] = []
            plants_reported: list[dict[str, Any]] = []
            planted_series: dict[str, Any] = {}

            for w in arm_worlds[arm]:
                wb = self.inputs_data["worlds"][w]
                if arm in (3, 5):
                    wr, wc = _build_held_world_ref(wb, arm)
                    worlds_ref[w] = wr
                    cases_ref[w] = wc
                    if arm == 3:
                        for n in (1, 2, 3, 9, 10):
                            checks.append(
                                {"name": f"{n} {w}", "residual": "0", "bound": "1", "passes": True}
                            )
                        if w == "S":
                            checks.append(
                                {
                                    "name": "7 S",
                                    "residual": "1e-15",
                                    "bound": "1e-14",
                                    "passes": True,
                                }
                            )
                    else:
                        checks.append(
                            {"name": f"10 {w}", "residual": "0", "bound": "1", "passes": True}
                        )
                        if wb["rotor"]["turned"]:
                            for n in (1, 2, 3, 9):
                                checks.append(
                                    {
                                        "name": f"{n} {w}",
                                        "residual": "0",
                                        "bound": "1",
                                        "passes": True,
                                    }
                                )
                        else:
                            checks.append(
                                {"name": f"5 {w}", "residual": "0", "bound": "1", "passes": True}
                            )
                elif arm == 4:
                    wr, wc = _build_arm4_world_ref(wb)
                    worlds_ref[w] = wr
                    cases_ref[w] = wc
                    for n in (4, 9, 10):
                        checks.append(
                            {"name": f"{n} {w}", "residual": "0", "bound": "1", "passes": True}
                        )
                    checks.append(
                        {"name": f"12 {w}", "residual": "0.99", "bound": "0.5", "passes": True}
                    )
                elif arm == 6:
                    reg_ref[w] = _build_arm6_world_ref(wb)
                    checks.append({"name": f"6 {w}", "residual": "0", "bound": "1", "passes": True})

            if arm == 3:
                # Populate Arm 3 plants (incl. single P22 row) & plants_reported for stop paths
                for pid, w, h, s in (
                    ("P1", "L2-0", 0.00390625, "population_work"),
                    ("P2", "Z-h", 0.0625, "omega"),
                    ("P3", "S", 0.0625, "theta"),
                    ("P4", "L2-h", 0.00390625, "omega"),
                    ("P6", "H", 0.0625, "omega"),
                    ("P8", "L3-1", 0.00390625, "theta"),
                    ("P9", "L2-0", 0.00390625, "theta"),
                ):
                    plants.append(self._make_plant_row(pid, "C3.1", s, "R", w, h, 1.0))
                plants.append(
                    self._make_plant_row("P10", "C3.2", "theta", "E", "L1-0", 0.00390625, 0.0)
                )
                # Single P22 row using exact e_gap at ceilings
                srh_segs = merged_schedule_segments(
                    self.inputs_data["worlds"]["SR-h"]["torque_pN_nm"],
                    self.inputs_data["worlds"]["SR-h"]["lock"],
                    1.0,
                )
                e_gap_ceil = compute_held_drive_e_gap(
                    self.inputs_data["worlds"]["SR-h"],
                    cases_ref["SR-h"]["segments"],
                    srh_segs,
                    1.0,
                    0.00390625,
                    CEILING_CONSTANTS,
                )
                with localcontext() as ctx:
                    ctx.prec = CALC_PREC
                    r_p22 = Decimal(1) / (Decimal(2) ** 20)
                plants.append(
                    self._make_plant_row(
                        "P22",
                        "C3.1",
                        "cycle_one_way_gap_relative",
                        "R",
                        "SR-h",
                        0.00390625,
                        1.0,
                        distance=fmt_dec(r_p22),
                        expected_tolerance=fmt_dec(e_gap_ceil),
                    )
                )
                # plants_reported for P1, P2, P3, P8, P9 (at step 1 = h)
                for pid, rname, ledger, h, rp_val in (
                    ("P1", "P1 L2-0 h=0.00390625", "rotor_energy", 0.00390625, "1.234e-11"),
                    ("P2", "P2 Z-h h=0.0625", "energy", 0.0625, "5.0e-9"),
                    ("P3", "P3 S h=0.0625", "rotor_turns", 0.0625, "2.5e-6"),
                    ("P8", "P8 L3-1 h=0.00390625", "rotor_turns", 0.00390625, "3.0e-5"),
                    ("P9", "P9 L2-0 h=0.00390625", "rotor_energy", 0.00390625, "4.0e-10"),
                ):
                    plants_reported.append(
                        {
                            "plant": pid,
                            "run": rname,
                            "ledger": ledger,
                            "times_s": [h, 2 * h],
                            "residual": [rp_val, rp_val],
                            "scale": [rp_val, rp_val],
                            "truncation": ["0", "0"],
                        }
                    )
            elif arm == 4:
                for pid, chk, ser, cls, st in (
                    ("P7", "C4.1", "n_P", "S", 0.0078125),
                    ("P11", "C4.2", "material", "R", 0.0078125),
                    ("P12", "C4.2", "turns", "R", 0.0078125),
                    ("P13", "C4.2", "rotor_energy", "R", 0.0078125),
                    ("P14", "C4.1", "n_N", "S", 0.0078125),
                    ("P15", "C4.3", "theta", "E", 0.0078125),
                    ("P16", "C4.3", "theta", "E", 0.015625),
                ):
                    plants.append(
                        self._make_plant_row(
                            pid,
                            chk,
                            ser,
                            cls,
                            "W4a",
                            st,
                            8.0,
                            planted_order="1.0" if pid == "P14" else None,
                        )
                    )
                for ledger, rp_val in (("material", "2.0e-8"), ("energy", "3.0e-9")):
                    plants_reported.append(
                        {
                            "plant": "P7",
                            "run": "P7 W4a h=0.0078125",
                            "ledger": ledger,
                            "times_s": [0.0078125, 0.015625],
                            "residual": [rp_val, rp_val],
                            "scale": [rp_val, rp_val],
                            "truncation": ["1e-13", "1e-13"],
                        }
                    )
                # Build synthetic P14 planted_series with exact first-order O(h) error (q = 1.0)
                w4_ref = worlds_ref["W4a"]
                p14_dict: dict[str, Any] = {}
                with localcontext() as ctx:
                    ctx.prec = CALC_PREC
                    for h_val in (0.03125, 0.015625, 0.0078125):
                        step_blk: dict[str, Any] = {}
                        for sn, amp in (("n_N", "1e-3"), ("V_PN", "2.0"), ("theta", "5.0")):
                            vals = []
                            for tv, rv in zip(
                                w4_ref["times_s"], w4_ref["series"][sn]["value"], strict=True
                            ):
                                if tv == 0.0:
                                    vals.append(rv)
                                else:
                                    vals.append(
                                        fmt_dec(
                                            Decimal(rv)
                                            + Decimal(amp) * Decimal(str(h_val)) * Decimal(str(tv))
                                        )
                                    )
                            step_blk[sn] = {"times_s": list(w4_ref["times_s"]), "value": vals}
                        p14_dict[f"W4a|{h_val}"] = step_blk
                planted_series["P14"] = p14_dict
            elif arm == 5:
                plants.append(
                    self._make_plant_row("P4", "C5.1", "omega", "R", "T5c", 0.00390625, 4.0)
                )
                plants.append(
                    self._make_plant_row("P5", "C5.1", "drag_heat", "R", "T5f", 0.00390625, 4.0)
                )
                plants.append(
                    self._make_plant_row("P6", "C5.1", "omega", "R", "T5f", 0.00390625, 4.0)
                )
                plants.append(
                    self._make_plant_row("P17", "C5.2", "theta", "E", "T5f", 0.00390625, 4.0)
                )
                plants_reported.append(
                    {
                        "plant": "P5",
                        "run": "P5 T5f h=0.00390625",
                        "ledger": "rotor_energy",
                        "times_s": [0.00390625],
                        "residual": ["6.0e-10"],
                        "scale": ["6.0e-10"],
                        "truncation": ["0"],
                    }
                )
            elif arm == 6:
                plants.append(
                    self._make_plant_row("P18", "C6.1", "supplied_drive_hi", "E", "G6a", None, None)
                )
                plants.append(self._make_plant_row("P19", "C6.1", "final", "E", "G6a", None, None))
                plants.append(
                    self._make_plant_row("P20", "C6.2", "reservoir_work", "R", "G6a", None, None)
                )
                for gw in ("G6a", "G6b", "G6c"):
                    plants.append(
                        self._make_plant_row(
                            "P21",
                            "C6.3",
                            "ratio",
                            "Z",
                            gw,
                            None,
                            None,
                            distance="780",
                            expected_tolerance="6",
                        )
                    )

            ref_payload = {
                "kind": REFERENCE_KIND_V3,
                "arm": arm,
                "inputs_sha256": self.inputs_sha,
                "constants": base_consts,
                "worlds": worlds_ref,
                "cases": cases_ref,
                "register": reg_ref,
                "plants": plants,
                "plants_reported": plants_reported,
                "planted_series": planted_series,
                "checks": checks,
                "reported": [],
                "provenance": {"revision": FAKE_REV, "sha256_of_this_file_excluded": True},
            }
            rpath = self.ref_dir / f"reference_arm{arm}.json"
            rpath.write_text(
                json.dumps(ref_payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
            )
            self.refs[arm] = ref_payload
            self.ref_paths[arm] = rpath

        # Build combined Arm 0 synthetic invented reference covering all 5 C0 sets.
        comb_ref = copy.deepcopy(self.refs[3])
        comb_ref["arm"] = 0
        for a in (4, 5, 6):
            comb_ref["worlds"].update(copy.deepcopy(self.refs[a]["worlds"]))
            comb_ref["cases"].update(copy.deepcopy(self.refs[a]["cases"]))
            comb_ref["register"].update(copy.deepcopy(self.refs[a]["register"]))
            comb_ref["plants"].extend(copy.deepcopy(self.refs[a]["plants"]))
            comb_ref["plants_reported"].extend(copy.deepcopy(self.refs[a]["plants_reported"]))
            comb_ref["planted_series"].update(copy.deepcopy(self.refs[a]["planted_series"]))
            for c in self.refs[a]["checks"]:
                if c["name"] not in ("8", "11"):
                    comb_ref["checks"].append(copy.deepcopy(c))
        self.invented_ref_path.write_text(
            json.dumps(comb_ref, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        self.invented_ref = comb_ref

    def _build_strings_note(self) -> None:
        runs_ids: dict[str, Any] = {}
        for r in self.inputs_data["runs"]:
            arm = r["arm"]
            wb = self.inputs_data["worlds"][r["world"]]
            if arm == 6:
                runs_ids[r["name"]] = {
                    "model": "cells.model.assembly_lineages@2",
                    "solver": "",
                    "kinds": [],
                    "laws": ["cells.reaction.stochastic_mass_action@1"],
                    "operators": [],
                }
            else:
                turned = bool(wb["rotor"]["turned"])
                runs_ids[r["name"]] = {
                    "model": "cells.model.resolved_pump_tissue@3",
                    "solver": "cells.solver.imex_ars222_face_electromigration@1",
                    "kinds": ["cells.kind.transporter@1"],
                    "laws": ["cells.cycle.ion_rotary_step@1"] if turned else [],
                    "operators": [],
                }

        self.strings_data = {
            "kind": REGISTERED_STRINGS_KIND_V3,
            "revision": FAKE_REV,
            "ids": {
                "model": "cells.model.resolved_pump_tissue@3",
                "inner_model": "cells.model.resolved_pump_tissue@3",
                "solver": "cells.solver.imex_ars222_face_electromigration@1",
                "kind": "cells.kind.transporter@1",
                "law": "cells.cycle.ion_rotary_step@1",
                "x2": "cells.execution.step_doubled_energy@1",
                "register_model": "cells.model.assembly_lineages@2",
                "register_reaction": "cells.reaction.stochastic_mass_action@1",
            },
            "runs": runs_ids,
            "ledgers": dict(FLOOR_LEDGERS),
            "roles": {
                "rotor_energy": "rotor_energy",
                "rotor_turns": "rotor_turns",
                "energy": "energy",
                "material": "local",
            },
            "constants_note": self.constants_path.name,
            "constants_sha256": self.constants_sha,
        }
        self.strings_path.write_text(
            json.dumps(self.strings_data, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )

    def _build_base_tables(self) -> None:
        by_arm: dict[int, dict[str, Any]] = {3: {}, 4: {}, 5: {}, 6: {}}
        for r in self.inputs_data["runs"]:
            arm = r["arm"]
            w = r["world"]
            wb = self.inputs_data["worlds"][w]
            restart_from = 2.5 if r.get("variant") == "restart at 2.5 s" else None
            ent = make_honest_entry(
                run_spec=r,
                world_block=wb,
                ref_world=self.refs[arm]["worlds"].get(w) if arm != 6 else None,
                ref_reg=self.refs[6]["register"].get(w) if arm == 6 else None,
                restart_from_s=restart_from,
            )
            # Make plant entries genuinely caught in the clean baseline suite!
            if r["role"] == "plant":
                pid = r["plant"]
                if pid == "P22":
                    # P22: gap jumps to 2^-20 at t>0 while forward and reverse stay honest!
                    ent["series"]["cycle_one_way_gap_relative"] = [
                        0.0 if t == 0.0 else math.ldexp(1.0, -20) for t in ent["t"]
                    ]
                elif pid in ("P1", "P3", "P5", "P8", "P9"):
                    # Stop cleanly with exact M1 + M2 at step 1
                    pr_list = [p for p in self.refs[arm]["plants_reported"] if p["plant"] == pid]
                    pr = pr_list[0]
                    led = pr["ledger"]
                    unit = FLOOR_LEDGERS[led]
                    rp_s = pr["residual"][0]
                    ent["status"] = "refused"
                    ent["refusal"] = {
                        "kind": "check",
                        "message": (
                            f"stop | {led} ledger: residual {rp_s} {unit}, tolerance 1e-17 {unit}"
                        ),
                        "time_s": pr["times_s"][0],
                    }
                    ent["t"] = [0.0]
                    ent["series"] = {k: [v[0]] for k, v in ent["series"].items()}
                elif pid == "P2":
                    for sn in (
                        "omega",
                        "theta",
                        "forward",
                        "reverse",
                        "external_work",
                        "population_work",
                        "kinetic_heat",
                    ):
                        ent["series"][sn] = [
                            v + (0.0 if i == 0 and sn != "omega" else 1e-2)
                            for i, v in enumerate(ent["series"][sn])
                        ]
                elif pid == "P4":
                    ser_l = (
                        "omega",
                        "theta",
                        "drag_heat",
                        "population_work",
                        "kinetic_heat",
                        "forward",
                        "reverse",
                    )
                    if arm == 5:
                        ser_l = (*ser_l, "external_work")
                    for sn in ser_l:
                        ent["series"][sn] = [
                            v + (0.0 if i == 0 and sn != "omega" else 1e-2)
                            for i, v in enumerate(ent["series"][sn])
                        ]
                elif pid == "P6":
                    ser_l = (
                        (
                            "omega",
                            "theta",
                            "drag_heat",
                            "population_work",
                            "kinetic_heat",
                            "forward",
                            "reverse",
                        )
                        if arm == 3
                        else ("omega", "theta", "drag_heat", "external_work")
                    )
                    for sn in ser_l:
                        ent["series"][sn] = [
                            v + (0.0 if i == 0 and sn != "omega" else 1e-2)
                            for i, v in enumerate(ent["series"][sn])
                        ]
                elif pid == "P7":
                    for sn in ("n_P", "n_N", "V_PN"):
                        ent["series"][sn] = [
                            v + (0.0 if i == 0 else 1e-1) for i, v in enumerate(ent["series"][sn])
                        ]
            by_arm[arm][r["name"]] = ent

        self.write_tables(self.table_dir, by_arm)
        self.tables = by_arm

    def write_tables(
        self,
        folder: Path,
        by_arm: dict[int, dict[str, Any]],
        *,
        raw_override: dict[int, str] | None = None,
    ) -> None:
        """Write table_arm{k}.json files and SHA256SUMS to ``folder``."""
        folder.mkdir(parents=True, exist_ok=True)
        sums_lines: list[str] = []
        for arm in sorted(by_arm.keys()):
            fname = f"table_arm{arm}.json"
            tpath = folder / fname
            if raw_override and arm in raw_override:
                tpath.write_text(raw_override[arm], encoding="utf-8")
            else:
                payload = {
                    "kind": TABLE_KIND_V3,
                    "arm": arm,
                    "runs": by_arm[arm],
                    "missing": [],
                    "units": dict(EXPECTED_UNITS_V3),
                }
                tpath.write_text(
                    json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
                )
            sums_lines.append(f"{sha256_file(tpath)}  {fname}")
        (folder / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
