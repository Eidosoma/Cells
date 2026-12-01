"""Complete judge self-test suite implementing all 20 self-tests T1-T20 (CRITERIA.md §5.3).

Run pinned to an isolated CPU with zero ``cells`` imports:
    taskset -c 15 python3 -m unittest validation.rotary_load_v2.judge.test_judge -v
"""

from __future__ import annotations

import copy
import json
import math
import tempfile
import unittest
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

from .c0 import verify_reference_file
from .math_v2 import (
    CALC_PREC,
    U_DEC,
    compute_arm6_e_b,
    compute_e_j,
    dec_from_str,
    world_theta_step,
)
from .plants import evaluate_plant_stop_path
from .rehearsal import run_rehearsal_fault_planter
from .schema import (
    EXPECTED_UNITS_V2,
    FLOOR_LEDGERS,
    RETRY_OWED_KIND_V2,
    TABLE_KIND_V2,
    EngineConstants,
    sha256_file,
    strict_load_json,
)
from .scoring import score_dataset
from .test_fixtures import MiniV2Suite, fmt_dec, make_honest_entry, sample_poisson_exact


def _find_entries(
    record: dict[str, Any],
    *,
    run: str | None = None,
    check: str | None = None,
    series: str | None = None,
    time_s: float | None = None,
    active_only: bool = True,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for e in record["entries"]:
        if active_only and e.get("superseded_by_retry"):
            continue
        if run is not None and e.get("run") != run:
            continue
        if check is not None and e.get("check") != check:
            continue
        if series is not None and e.get("series") != series:
            continue
        if time_s is not None and (
            e.get("time_s") is None or abs(float(e["time_s"]) - time_s) > 1e-12
        ):
            continue
        out.append(e)
    return out


class JudgeSelfTestsT1ToT20(unittest.TestCase):
    """All 20 mandatory judge self-tests T1-T20 for ``rotary-load-v2``."""

    _tmp_ctx: tempfile.TemporaryDirectory[str]
    suite: MiniV2Suite

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_ctx = tempfile.TemporaryDirectory(prefix="rlv2_judge_tests_")
        cls.suite = MiniV2Suite(Path(cls._tmp_ctx.name) / "base")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_ctx.cleanup()

    def _score_mutated(
        self,
        tables_mut: dict[int, dict[str, Any]] | None = None,
        *,
        raw_override: dict[int, str] | None = None,
        retry_tables: dict[int, dict[str, Any]] | None = None,
        strings_override: dict[str, Any] | str | None = None,
        strings_missing: bool = False,
        constants_override: dict[str, Any] | str | None = None,
        constants_missing: bool = False,
        corrupt_sums_arm: int | None = None,
        drop_sums: bool = False,
        mark_format_sample_arm: int | None = None,
        write_retry_owed: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Write mutated tables/notes to an isolated temp directory and run full judge."""
        with tempfile.TemporaryDirectory(prefix="rlv2_case_") as tmp:
            troot = Path(tmp)
            tdir = troot / "table"
            by_arm = copy.deepcopy(self.suite.tables) if tables_mut is None else tables_mut
            self.suite.write_tables(tdir, by_arm, raw_override=raw_override)

            if drop_sums:
                (tdir / "SHA256SUMS").unlink()
            elif corrupt_sums_arm is not None:
                sums_txt = (tdir / "SHA256SUMS").read_text(encoding="utf-8")
                bad = sums_txt.replace(
                    sha256_file(tdir / f"table_arm{corrupt_sums_arm}.json"), "0" * 64
                )
                (tdir / "SHA256SUMS").write_text(bad, encoding="utf-8")

            fmt_files: list[Path] = []
            if mark_format_sample_arm is not None:
                fn = troot / "FORMAT-SAMPLE-SHA256SUMS.txt"
                dig = sha256_file(tdir / f"table_arm{mark_format_sample_arm}.json")
                fn.write_text(
                    f"{dig}  table/table_arm{mark_format_sample_arm}.json\n", encoding="utf-8"
                )
                fmt_files = [fn]

            rdir: Path | None = None
            if retry_tables is not None:
                rdir = troot / "table-retry"
                self.suite.write_tables(rdir, retry_tables)

            c_path: Path | None
            if constants_missing:
                c_path = troot / "missing-constants.json"
            elif constants_override is not None:
                c_path = troot / "ENGINE-CONSTANTS-custom.json"
                if isinstance(constants_override, str):
                    c_path.write_text(constants_override, encoding="utf-8")
                else:
                    c_path.write_text(
                        json.dumps(constants_override, indent=1) + "\n", encoding="utf-8"
                    )
            else:
                c_path = self.suite.constants_path

            s_path: Path | None
            if strings_missing:
                s_path = None
            elif strings_override is not None:
                s_path = troot / "registered_strings.json"
                if isinstance(strings_override, str):
                    s_path.write_text(strings_override, encoding="utf-8")
                else:
                    s_path.write_text(
                        json.dumps(strings_override, indent=1) + "\n", encoding="utf-8"
                    )
            else:
                s_path = self.suite.strings_path

            ro_path = (troot / "table-retry" / "retry_owed.json") if write_retry_owed else None
            rec = score_dataset(
                inputs_path=self.suite.inputs_path,
                ref_paths_by_arm=self.suite.ref_paths,
                table_dir=tdir,
                strings_path=s_path,
                constants_path=c_path,
                retry_dir=rdir,
                format_sample_hash_files=fmt_files,
                write_retry_owed_path=ro_path,
            )
            ro_data = strict_load_json(ro_path).data if (ro_path and ro_path.is_file()) else None
            return rec, ro_data

    def test_00_baseline_clean_suite_passes_c0_and_all_22_plants(self) -> None:
        """Sanity check: clean baseline passes C0, Arms 3-6, all 22 plants, and FR-61/FR-62."""
        rec, ro = self._score_mutated(write_retry_owed=True)
        for k, v in rec["c0"].items():
            self.assertTrue(v["accepted"], f"C0 refused {k}: {v['reasons']}")
        self.assertTrue(rec["strings_note"]["valid"], rec["strings_note"])
        self.assertTrue(rec["constants_note"]["valid"], rec["constants_note"])
        for arm in (3, 4, 5, 6):
            self.assertEqual(rec["arms"][arm]["verdict"], "PASS", f"Arm {arm}: {rec['arms'][arm]}")
        for i in range(1, 23):
            pid = f"P{i}"
            self.assertEqual(
                rec["plants"][pid]["outcome"], "CAUGHT", f"{pid}: {rec['plants'][pid]}"
            )
        self.assertEqual(rec["requests"]["FR-61"]["verdict"], "PASS", rec["requests"]["FR-61"])
        self.assertEqual(rec["requests"]["FR-62"]["verdict"], "PASS", rec["requests"]["FR-62"])
        assert ro is not None
        self.assertEqual(ro["kind"], RETRY_OWED_KIND_V2)
        self.assertEqual(ro["runs"], [])

    # ------------------------------------------------------------------
    # T1: omega written wrongly at t=0, switch time, zero-torque start, horizon
    # ------------------------------------------------------------------
    def test_T01_omega_at_t0_switch_zero_torque_and_horizon(self) -> None:
        # 1) omega(0) = 0 in Arm 3 (L2-0) and Arm 5 (T5c) -> C3.1 and C5.1 fail
        t1 = copy.deepcopy(self.suite.tables)
        t1[3]["L2-0 h=0.0625"]["series"]["omega"][0] = 0.0
        t1[5]["T5c h=0.015625"]["series"]["omega"][0] = 0.0
        rec, _ = self._score_mutated(t1)
        e3 = _find_entries(rec, run="L2-0 h=0.0625", check="C3.1", series="omega", time_s=0.0)
        e5 = _find_entries(rec, run="T5c h=0.015625", check="C5.1", series="omega", time_s=0.0)
        self.assertEqual(e3[0]["verdict"], "FAIL")
        self.assertEqual(e5[0]["verdict"], "FAIL")

        # 2) omega at switch time t=0.125 of T5c set to old segment speed -> C5.1 fails
        t2 = copy.deepcopy(self.suite.tables)
        ent_t5c = t2[5]["T5c h=0.015625"]
        idx_sw = ent_t5c["t"].index(0.125)
        ent_t5c["series"]["omega"][idx_sw] = ent_t5c["series"]["omega"][0]
        rec2, _ = self._score_mutated(t2)
        e_sw = _find_entries(rec2, run="T5c h=0.015625", check="C5.1", series="omega", time_s=0.125)
        self.assertEqual(e_sw[0]["verdict"], "FAIL")

        # 3) omega at T5f zero-torque start (t=1.25 s) set to old segment speed -> C5.2 fails
        # 4) omega at T5f horizon (t=4.0 s, final zero-torque [3.84375, 4.0]) nonzero -> C5.2 fails
        t3 = copy.deepcopy(self.suite.tables)
        ent_t5f = t3[5]["T5f h=0.015625"]
        idx_zstart = ent_t5f["t"].index(1.25)
        idx_prev = ent_t5f["t"].index(1.1875)
        ent_t5f["series"]["omega"][idx_zstart] = ent_t5f["series"]["omega"][idx_prev]
        ent_t5f["series"]["omega"][-1] = 1e-6
        rec3, _ = self._score_mutated(t3)
        e_zs = _find_entries(rec3, run="T5f h=0.015625", check="C5.2", series="omega", time_s=1.25)
        e_hz = _find_entries(rec3, run="T5f h=0.015625", check="C5.2", series="omega", time_s=4.0)
        self.assertEqual(e_zs[0]["verdict"], "FAIL")
        self.assertEqual(e_hz[0]["verdict"], "FAIL")

    # ------------------------------------------------------------------
    # T2: structural zero set to smallest subnormal 2^-1074
    # ------------------------------------------------------------------
    def test_T02_structural_zero_subnormal_fails(self) -> None:
        sub = math.ldexp(1.0, -1074)
        self.assertGreater(sub, 0.0)
        t = copy.deepcopy(self.suite.tables)
        t[3]["L1-0 h=0.0625"]["series"]["external_work"][5] = sub
        t[3]["Z-h h=0.0625"]["series"]["drag_heat"][3] = sub
        t[3]["L1-0 h=0.0625"]["series"]["cycle_one_way_gap_relative"][0] = sub
        t[4]["W4a h=0.03125"]["series"]["external_work"][2] = sub
        t[5]["T5f h=0.015625"]["series"]["theta"][0] = sub
        rec, _ = self._score_mutated(t)
        self.assertEqual(
            _find_entries(
                rec, run="L1-0 h=0.0625", check="C3.2", series="external_work", time_s=5 * 0.0625
            )[0]["verdict"],
            "FAIL",
        )
        self.assertEqual(
            _find_entries(
                rec, run="Z-h h=0.0625", check="C3.2", series="drag_heat", time_s=3 * 0.0625
            )[0]["verdict"],
            "FAIL",
        )
        self.assertEqual(
            _find_entries(
                rec,
                run="L1-0 h=0.0625",
                check="C3.2",
                series="cycle_one_way_gap_relative",
                time_s=0.0,
            )[0]["verdict"],
            "FAIL",
        )
        self.assertEqual(
            _find_entries(
                rec, run="W4a h=0.03125", check="C4.3", series="external_work", time_s=1.0
            )[0]["verdict"],
            "FAIL",
        )
        self.assertEqual(
            _find_entries(rec, run="T5f h=0.015625", check="C5.2", series="theta", time_s=0.0)[0][
                "verdict"
            ],
            "FAIL",
        )

    # ------------------------------------------------------------------
    # T3: D — stopped honest runs, domain refusal, harness+M1 stop, checks fail, Arm 6 check refusal
    # ------------------------------------------------------------------
    def test_T03_d_stops_and_refusals(self) -> None:
        # 1) Honest run refused with kind 'check' -> FAIL
        t1 = copy.deepcopy(self.suite.tables)
        t1[3]["L1-0 h=0.0625"]["status"] = "refused"
        t1[3]["L1-0 h=0.0625"]["refusal"] = {
            "kind": "check",
            "message": "energy ledger: residual 1e-6 pJ, tolerance 1e-12 pJ",
            "time_s": 0.0625,
        }
        rec1, _ = self._score_mutated(t1)
        self.assertEqual(rec1["runs"]["L1-0 h=0.0625"]["verdict"], "FAIL")
        self.assertEqual(rec1["runs"]["L1-0 h=0.0625"]["d_verdict"], "FAIL")

        # 2) Honest run refused with kind 'domain' (no M1) -> REFUSED / INCONC, NOT FAIL
        t2 = copy.deepcopy(self.suite.tables)
        t2[3]["L1-0 h=0.0625"]["status"] = "refused"
        t2[3]["L1-0 h=0.0625"]["refusal"] = {
            "kind": "domain",
            "message": "the argument bound exceeded",
            "time_s": None,
        }
        rec2, _ = self._score_mutated(t2)
        self.assertEqual(rec2["runs"]["L1-0 h=0.0625"]["d_verdict"], "REFUSED")
        self.assertEqual(rec2["runs"]["L1-0 h=0.0625"]["verdict"], "INCONC")
        self.assertEqual(rec2["arms"][3]["verdict"], "INCONC")

        # 3) Honest run refused 'harness' whose message meets M1's form -> STOP -> FAIL
        t3 = copy.deepcopy(self.suite.tables)
        t3[3]["L1-0 h=0.0625"]["status"] = "refused"
        t3[3]["L1-0 h=0.0625"]["refusal"] = {
            "kind": "harness",
            "message": (
                "wrapped error: rotor_energy ledger: "
                "residual 2.0e-8 pJ, tolerance 1.0e-15 pJ"
            ),
            "time_s": None,
        }
        rec3, _ = self._score_mutated(t3)
        self.assertEqual(rec3["runs"]["L1-0 h=0.0625"]["d_verdict"], "FAIL")
        self.assertEqual(rec3["runs"]["L1-0 h=0.0625"]["verdict"], "FAIL")

        # 4) Completed honest run whose checks hold |residual| > tolerance -> FAIL
        t4 = copy.deepcopy(self.suite.tables)
        t4[3]["L1-0 h=0.0625"]["checks"]["energy"] = {"residual": 1e-8, "tolerance": 1e-12}
        rec4, _ = self._score_mutated(t4)
        self.assertEqual(rec4["runs"]["L1-0 h=0.0625"]["d_verdict"], "FAIL")
        self.assertEqual(rec4["runs"]["L1-0 h=0.0625"]["verdict"], "FAIL")

        # 5) Arm 6 register run refused 'check' -> C6.4 FAIL
        t5 = copy.deepcopy(self.suite.tables)
        t5[6]["G6a"]["status"] = "refused"
        t5[6]["G6a"]["refusal"] = {
            "kind": "check",
            "message": "energy ledger: residual 1e-5 pJ, tolerance 1e-12 pJ",
            "time_s": 21.0,
        }
        rec5, _ = self._score_mutated(t5)
        self.assertEqual(rec5["runs"]["G6a"]["d_check"], "C6.4")
        self.assertEqual(rec5["runs"]["G6a"]["d_verdict"], "FAIL")
        self.assertEqual(rec5["runs"]["G6a"]["verdict"], "FAIL")

    # ------------------------------------------------------------------
    # T4: Class S order high side q = 3 -> INCONC by order, retry owed
    # ------------------------------------------------------------------
    def test_T04_class_s_order_q3_inconc_owes_retry(self) -> None:
        t = copy.deepcopy(self.suite.tables)
        # Inject O(h^3) error on V_PN across (h1, h2, h3): d2/d1 = (8-1)/(1-1/8) = 8 => q = 3!
        eps = 1e-4
        for rname, factor in (
            ("W4a h=0.03125", 8.0),
            ("W4a h=0.015625", 1.0),
            ("W4a h=0.0078125", 0.125),
        ):
            t[4][rname]["series"]["V_PN"][-1] += factor * eps
        rec, ro = self._score_mutated(t, write_retry_owed=True)
        e = _find_entries(rec, check="C4.1", series="V_PN")[0]
        self.assertEqual(e["verdict"], "INCONC")
        self.assertTrue(e["owed_retry"])
        self.assertAlmostEqual(float(e["q"]), 3.0, places=3)
        assert ro is not None
        self.assertIn("W4a h=0.00390625 retry", ro["runs"])

    # ------------------------------------------------------------------
    # T5: Class S one-sided differences (one <= 10 e_round, one > 10 e_round)
    # ------------------------------------------------------------------
    def test_T05_class_s_one_sided_inconc_and_fail(self) -> None:
        # First get e_round for W4a V_PN
        base_rec, _ = self._score_mutated()
        e_round = float(_find_entries(base_rec, check="C4.1", series="V_PN")[0]["e_round"])

        # Subcase A: d2 = 20*e_round (> 10 e_round), d1 = 0, err_h3 = 0 <= tau -> INCONC + retry
        t_a = copy.deepcopy(self.suite.tables)
        t_a[4]["W4a h=0.03125"]["series"]["V_PN"][-1] += 20.0 * e_round
        rec_a, _ = self._score_mutated(t_a)
        ea = _find_entries(rec_a, check="C4.1", series="V_PN")[0]
        self.assertEqual(ea["order_state"], "one_sided")
        self.assertEqual(ea["verdict"], "INCONC")
        self.assertTrue(ea["owed_retry"])

        # Subcase B: d2 = 20 * e_round, d1 = 0, err_h3 = 50 * e_round > tau -> FAIL, no retry owed
        t_b = copy.deepcopy(self.suite.tables)
        t_b[4]["W4a h=0.03125"]["series"]["V_PN"][-1] += 70.0 * e_round
        t_b[4]["W4a h=0.015625"]["series"]["V_PN"][-1] += 50.0 * e_round
        t_b[4]["W4a h=0.0078125"]["series"]["V_PN"][-1] += 50.0 * e_round
        rec_b, _ = self._score_mutated(t_b)
        eb = _find_entries(rec_b, check="C4.1", series="V_PN")[0]
        self.assertEqual(eb["order_state"], "one_sided")
        self.assertEqual(eb["verdict"], "FAIL")
        self.assertFalse(eb["owed_retry"])

    # ------------------------------------------------------------------
    # T6: Arm 4 retry workflow & dropped coarse run bound (h1/h4)^(5/2) tau'
    # ------------------------------------------------------------------
    def test_T06_arm4_retry_and_dropped_coarse_run(self) -> None:
        # Trigger retry on V_PN (q=3 on h1,h2,h3), then resolve at q=2 on (h2,h3,h4)
        t = copy.deepcopy(self.suite.tables)
        # h2=4e-5, h3=1e-5, h4=2.5e-6 => d1'=7.5e-6 (> 10 e_round), d2'=3e-5 => q'=2.0, tau'~7.5e-6
        # For h1: err = 3.4e-4 => d2 = 3.0e-4, d1 = 3.0e-5 => q = log2(10) = 3.32 -> owed retry!
        # Coarse bound = (8)^(2.5) * tau' ≈ 181 * 7.58e-6 ≈ 1.37e-3 -> 3.4e-4 PASSES coarse check!
        t[4]["W4a h=0.03125"]["series"]["V_PN"][-1] += 3.4e-4
        t[4]["W4a h=0.015625"]["series"]["V_PN"][-1] += 4.0e-5
        t[4]["W4a h=0.0078125"]["series"]["V_PN"][-1] += 1.0e-5

        retry_spec = {
            "name": "W4a h=0.00390625 retry",
            "arm": 4,
            "world": "W4a",
            "step": {"s": 0.00390625},
            "role": "judged",
            "variant": None,
            "plant": None,
            "energy_check": {"cap": 0.002},
            "seed": None,
            "is_retry": True,
        }
        ent_h4 = make_honest_entry(
            run_spec=retry_spec,
            world_block=self.suite.inputs_data["worlds"]["W4a"],
            ref_world=self.suite.refs[4]["worlds"]["W4a"],
        )
        ent_h4["series"]["V_PN"][-1] += 2.5e-6
        rec_pass, ro_pass = self._score_mutated(
            t, retry_tables={4: {"W4a h=0.00390625 retry": ent_h4}}, write_retry_owed=True
        )
        assert ro_pass is not None
        self.assertEqual(ro_pass["kind"], RETRY_OWED_KIND_V2)
        self.assertEqual(ro_pass["runs"], ["W4a h=0.00390625 retry"])
        e_vpn = _find_entries(rec_pass, check="C4.1", series="V_PN")[0]
        self.assertTrue(e_vpn["is_retry"])
        self.assertEqual(e_vpn["verdict"], "PASS", e_vpn)

        # Now make dropped coarse h1 err > (h1/h4)^(5/2)*tau' (~1.37e-3 -> use 1e-1) -> FAIL!
        t_bad = copy.deepcopy(t)
        t_bad[4]["W4a h=0.03125"]["series"]["V_PN"][-1] += 1e-1
        rec_fail, _ = self._score_mutated(
            t_bad, retry_tables={4: {"W4a h=0.00390625 retry": ent_h4}}
        )
        e_bad = _find_entries(rec_fail, check="C4.1", series="V_PN")[0]
        self.assertEqual(e_bad["verdict"], "FAIL")
        self.assertIn("dropped coarse run", e_bad["reason"])

    # ------------------------------------------------------------------
    # T7: Arm 4 C4.2 starts at t = 0
    # ------------------------------------------------------------------
    def test_T07_arm4_c42_starts(self) -> None:
        t = copy.deepcopy(self.suite.tables)
        ent = t[4]["W4a h=0.03125"]
        u_f = float(U_DEC)
        ent["series"]["n_P"][0] += 8.0 * u_f * abs(ent["series"]["n_P"][0])
        ent["series"]["n_N"][0] += 8.0 * u_f * abs(ent["series"]["n_N"][0])
        ent["series"]["V_PN"][0] += 2.0e-6

        # Compute exact e_omega(0) using start magnitudes & filed constants
        c = EngineConstants(52, Decimal(906), Decimal(966), Decimal(973), Decimal(60))
        st = self.suite.refs[4]["cases"]["W4a"]["start"]
        ej0 = compute_e_j(
            dec_from_str(st["j_free_fprime"]),
            dec_from_str(st["j_star"]),
            dec_from_str(st["j_plus"]),
            dec_from_str(st["j_minus"]),
            c,
        )
        theta_step = world_theta_step(10)
        om0 = dec_from_str(self.suite.refs[4]["worlds"]["W4a"]["series"]["omega"]["value"][0])
        e_om0 = float(theta_step * ej0 + Decimal(8) * U_DEC * abs(om0))
        ent["series"]["omega"][0] += 2.0 * e_om0

        rec, _ = self._score_mutated(t)
        for s in ("start:n_P", "start:n_N", "start:V_PN", "start:omega"):
            es = _find_entries(rec, run="W4a h=0.03125", check="C4.2", series=s)
            self.assertEqual(es[0]["verdict"], "FAIL", f"{s}: {es}")

    # ------------------------------------------------------------------
    # T8: omega = 2^-1074 inside lock (W4a [4.5, 5.5)) and zero-torque segment (T5f)
    # ------------------------------------------------------------------
    def test_T08_omega_subnormal_in_lock_and_zero_torque(self) -> None:
        sub = math.ldexp(1.0, -1074)
        t = copy.deepcopy(self.suite.tables)
        ent4 = t[4]["W4a h=0.03125"]
        ent4["series"]["omega"][ent4["t"].index(5.0)] = sub
        ent5 = t[5]["T5f h=0.015625"]
        ent5["series"]["omega"][ent5["t"].index(1.3125)] = sub
        rec, _ = self._score_mutated(t)
        self.assertEqual(
            _find_entries(rec, run="W4a h=0.03125", check="C4.3", series="omega", time_s=5.0)[0][
                "verdict"
            ],
            "FAIL",
        )
        self.assertEqual(
            _find_entries(rec, run="T5f h=0.015625", check="C5.2", series="omega", time_s=1.3125)[
                0
            ]["verdict"],
            "FAIL",
        )

    # ------------------------------------------------------------------
    # T9: Arm 6 C6.1 start shifted + v2 non-dyadic quadratic e_b verification!
    # ------------------------------------------------------------------
    def test_T09_arm6_start_shifted_and_v2_nondyadic_eb(self) -> None:
        # 1) Shift one lane's start state -> C6.1 start FAILS
        t1 = copy.deepcopy(self.suite.tables)
        t1[6]["G6a"]["lanes"]["start"][42] = (t1[6]["G6a"]["lanes"]["start"][42] + 1) % 3
        rec1, _ = self._score_mutated(t1)
        self.assertEqual(
            _find_entries(rec1, run="G6a", check="C6.1", series="start")[0]["verdict"], "FAIL"
        )

        # 2) Verify v2 Arm 6 non-dyadic e_b (A=4.2, w=1.9 => A-w=2.3, k0=16.0):
        #    Error strictly between v1 linear bound and v2 quadratic e_b PASSES C6.2;
        #    error above v2 quadratic e_b FAILS C6.2!
        t2 = copy.deepcopy(self.suite.tables)
        g6a_lanes = t2[6]["G6a"]["lanes"]
        fp0 = g6a_lanes["forward"][0]
        fm0 = g6a_lanes["reverse"][0]
        n_tot = fp0 + fm0
        v1_lin = float(Decimal(16) * Decimal(n_tot + 1) * U_DEC * (Decimal("4.2") + Decimal("1.9")))
        v2_eb = float(compute_arm6_e_b(fp0, fm0, 4.2, 1.9, 16.0))
        self.assertGreater(v2_eb, 2.0 * v1_lin, "Non-dyadic v2 e_b must exceed v1 linear bound")

        mid_err = 0.5 * (v1_lin + v2_eb)
        g6a_lanes["reservoir_work"][0] += mid_err
        g6a_lanes["heat"][0] += mid_err
        rec_mid, _ = self._score_mutated(t2)
        self.assertEqual(
            _find_entries(rec_mid, run="G6a", check="C6.2", series="reservoir_work")[0]["verdict"],
            "PASS",
        )
        self.assertEqual(
            _find_entries(rec_mid, run="G6a", check="C6.2", series="heat")[0]["verdict"], "PASS"
        )

        t3 = copy.deepcopy(self.suite.tables)
        t3[6]["G6a"]["lanes"]["reservoir_work"][0] += 1.5 * v2_eb
        t3[6]["G6a"]["lanes"]["heat"][0] += 1.5 * v2_eb
        rec_hi, _ = self._score_mutated(t3)
        self.assertEqual(
            _find_entries(rec_hi, run="G6a", check="C6.2", series="reservoir_work")[0]["verdict"],
            "FAIL",
        )
        self.assertEqual(
            _find_entries(rec_hi, run="G6a", check="C6.2", series="heat")[0]["verdict"], "FAIL"
        )

    # ------------------------------------------------------------------
    # T10: Arm 6 C6.3 statistical Z tests from exact Poisson draws
    # ------------------------------------------------------------------
    def test_T10_arm6_z_mean_spread_and_ratio(self) -> None:
        # 1) Honest draws pass (already checked in baseline, re-verify explicitly)
        rec0, _ = self._score_mutated()
        for w in ("G6a", "G6b", "G6c"):
            for e in _find_entries(rec0, run=w, check="C6.3"):
                self.assertEqual(e["verdict"], "PASS", e)

        # 2) Shift each count by 7 SE -> fails its z_mean
        t_m = copy.deepcopy(self.suite.tables)
        reg_a = self.suite.refs[6]["register"]["G6a"]
        m_lanes = 2048
        se_f = math.sqrt(float(Decimal(reg_a["forward"]["var"])) / m_lanes)
        se_r = math.sqrt(float(Decimal(reg_a["reverse"]["var"])) / m_lanes)
        shift_f = int(math.ceil(7.5 * se_f))
        shift_r = int(math.ceil(7.5 * se_r))
        t_m[6]["G6a"]["lanes"]["forward"] = [x + shift_f for x in t_m[6]["G6a"]["lanes"]["forward"]]
        rec_mf, _ = self._score_mutated(t_m)
        self.assertEqual(
            _find_entries(rec_mf, run="G6a", check="C6.3", series="forward_mean")[0]["verdict"],
            "FAIL",
        )
        self.assertEqual(
            _find_entries(rec_mf, run="G6a", check="C6.3", series="net_mean")[0]["verdict"], "FAIL"
        )

        t_mr = copy.deepcopy(self.suite.tables)
        t_mr[6]["G6a"]["lanes"]["reverse"] = [
            x + shift_r for x in t_mr[6]["G6a"]["lanes"]["reverse"]
        ]
        rec_mr, _ = self._score_mutated(t_mr)
        self.assertEqual(
            _find_entries(rec_mr, run="G6a", check="C6.3", series="reverse_mean")[0]["verdict"],
            "FAIL",
        )

        # 3) Zero spread (constant rounded mean) -> fails every z_spread
        t_sp = copy.deepcopy(self.suite.tables)
        mf = round(float(Decimal(reg_a["forward"]["mean"])))
        mr = round(float(Decimal(reg_a["reverse"]["mean"])))
        t_sp[6]["G6a"]["lanes"]["forward"] = [mf] * m_lanes
        t_sp[6]["G6a"]["lanes"]["reverse"] = [mr] * m_lanes
        rec_sp, _ = self._score_mutated(t_sp)
        for s in ("forward_spread", "reverse_spread", "net_spread"):
            self.assertEqual(
                _find_entries(rec_sp, run="G6a", check="C6.3", series=s)[0]["verdict"], "FAIL"
            )

        # 4) Exchange forward & reverse on G6a and G6c -> fails z_L
        t_ex = copy.deepcopy(self.suite.tables)
        for w in ("G6a", "G6c"):
            lanes_w = t_ex[6][w]["lanes"]
            lanes_w["forward"], lanes_w["reverse"] = lanes_w["reverse"], lanes_w["forward"]
        rec_ex, _ = self._score_mutated(t_ex)
        self.assertEqual(
            _find_entries(rec_ex, run="G6a", check="C6.3", series="ratio")[0]["verdict"], "FAIL"
        )
        self.assertEqual(
            _find_entries(rec_ex, run="G6c", check="C6.3", series="ratio")[0]["verdict"], "FAIL"
        )

        # 5) On stall G6b, draw forward with mean raised by exp(16 * s_L) -> fails z_L
        t_st = copy.deepcopy(self.suite.tables)
        reg_b = self.suite.refs[6]["register"]["G6b"]
        mu_p = float(Decimal(reg_b["mu_plus"]))
        s_l = float(Decimal(reg_b["ratio_se"]))
        t_st[6]["G6b"]["lanes"]["forward"] = sample_poisson_exact(
            mu_p * math.exp(16.0 * s_l), m_lanes, 999991
        )
        rec_st, _ = self._score_mutated(t_st)
        self.assertEqual(
            _find_entries(rec_st, run="G6b", check="C6.3", series="ratio")[0]["verdict"], "FAIL"
        )

    # ------------------------------------------------------------------
    # T11: M1 stop message checks (all 5 cases, incl. energy vs rotor_energy guard)
    # ------------------------------------------------------------------
    def test_T11_m1_stop_messages(self) -> None:
        # 1) Digits removed -> NOT_CAUGHT
        t1 = copy.deepcopy(self.suite.tables)
        t1[3]["P1 L2-0 h=0.00390625"]["refusal"]["message"] = (
            "rotor_energy ledger: residual  pJ, tolerance  pJ"
        )
        r1, _ = self._score_mutated(t1)
        self.assertEqual(r1["plants"]["P1"]["outcome"], "NOT_CAUGHT")

        # 2) Naming only another ledger of the note -> UNSCORABLE
        t2 = copy.deepcopy(self.suite.tables)
        t2[3]["P1 L2-0 h=0.00390625"]["refusal"]["message"] = (
            "charge ledger: residual 1.0e-5 C, tolerance 1.0e-12 C"
        )
        r2, _ = self._score_mutated(t2)
        self.assertEqual(r2["plants"]["P1"]["outcome"], "UNSCORABLE")

        # 3) |residual| <= tolerance -> NOT_CAUGHT
        t3 = copy.deepcopy(self.suite.tables)
        t3[3]["P1 L2-0 h=0.00390625"]["refusal"]["message"] = (
            "rotor_energy ledger: residual 1.0e-15 pJ, tolerance 1.0e-12 pJ"
        )
        r3, _ = self._score_mutated(t3)
        self.assertEqual(r3["plants"]["P1"]["outcome"], "NOT_CAUGHT")

        # 4) Refused 'check' naming no ledger of the note -> NOT_CAUGHT
        t4 = copy.deepcopy(self.suite.tables)
        t4[3]["P1 L2-0 h=0.00390625"]["refusal"]["message"] = "generic accounting failure"
        r4, _ = self._score_mutated(t4)
        self.assertEqual(r4["plants"]["P1"]["outcome"], "NOT_CAUGHT")

        # 5) P2 (names 'energy'), message only has 'rotor_energy' -> UNSCORABLE (no substring leak!)
        t5 = copy.deepcopy(self.suite.tables)
        t5[3]["P2 Z-h h=0.0625"]["status"] = "refused"
        t5[3]["P2 Z-h h=0.0625"]["refusal"] = {
            "kind": "check",
            "message": "rotor_energy ledger: residual 5.0e-9 pJ, tolerance 1.0e-17 pJ",
            "time_s": 0.0625,
        }
        r5, _ = self._score_mutated(t5)
        self.assertEqual(r5["plants"]["P2"]["outcome"], "UNSCORABLE")

    # ------------------------------------------------------------------
    # T12: M2 stop message checks (10x tol fail, multi-clause fail, printed-digits rule)
    # ------------------------------------------------------------------
    def test_T12_m2_stop_messages_and_printed_digits(self) -> None:
        # 1) Residual 10 tolerances away from R_p (1.234e-11) -> NOT_CAUGHT
        t1 = copy.deepcopy(self.suite.tables)
        t1[3]["P1 L2-0 h=0.00390625"]["refusal"]["message"] = (
            "rotor_energy ledger: residual 1.244e-11 pJ, tolerance 1.0e-14 pJ"
        )
        r1, _ = self._score_mutated(t1)
        self.assertEqual(r1["plants"]["P1"]["outcome"], "NOT_CAUGHT")

        # 2) Two row clauses on P7 (local+energy) + 'outside': 1 passes, 1 fails -> NOT_CAUGHT
        t2 = copy.deepcopy(self.suite.tables)
        t2[4]["P7 W4a h=0.0078125"]["status"] = "refused"
        t2[4]["P7 W4a h=0.0078125"]["refusal"] = {
            "kind": "check",
            "message": (
                "local ledger: residual 2.0e-8 fmol, tolerance 1.0e-15 fmol; "
                "outside ledger: residual 2.0e-8 fmol, tolerance 1.0e-15 fmol; "
                "energy ledger: residual 5.0e-9 pJ, tolerance 1.0e-15 pJ"
            ),
            "time_s": 0.0078125,
        }
        r2, _ = self._score_mutated(t2)
        self.assertEqual(r2["plants"]["P7"]["outcome"], "NOT_CAUGHT")

        # 2b) Both row clauses on P7 pass M2 (resolving engine 'local' -> role 'material') -> CAUGHT
        t2b = copy.deepcopy(t2)
        t2b[4]["P7 W4a h=0.0078125"]["refusal"]["message"] = (
            "local ledger: residual 2.0e-8 fmol, tolerance 1.0e-15 fmol; "
            "outside ledger: residual 2.0e-8 fmol, tolerance 1.0e-15 fmol; "
            "energy ledger: residual 3.0e-9 pJ, tolerance 1.0e-15 pJ"
        )
        r2b, _ = self._score_mutated(t2b)
        self.assertEqual(r2b["plants"]["P7"]["outcome"], "CAUGHT")

        # 3) Printed-digits rule on 1.234e-11 (ulp = 1e-14):
        #    distance exceeds other terms by 0.4 ulp -> CAUGHT; by 0.6 ulp -> NOT_CAUGHT!
        from fractions import Fraction

        s_r = Decimal("1.234e-11")
        s_stop = 1
        tol_dec = Decimal("1.0e-16")
        other_terms = tol_dec + Decimal(32) * Decimal(s_stop + 1) * U_DEC * s_r
        ulp = Decimal("1e-14")
        res_printed = Decimal("1.234e-11")
        refusal = {
            "kind": "check",
            "message": "rotor_energy ledger: residual 1.234e-11 pJ, tolerance 1.0e-16 pJ",
            "time_s": 0.00390625,
        }
        # 0.4 ulp excess -> holds (<= 0.5 ulp)
        rp_pass = res_printed + other_terms + Decimal("0.4") * ulp
        idx_pass = {
            ("P1", "P1 L2-0 h=0.00390625", "rotor_energy"): {
                Fraction(1, 256): (rp_pass, s_r, Decimal(0))
            }
        }
        ev_pass = evaluate_plant_stop_path(
            plant_id="P1",
            run_name="P1 L2-0 h=0.00390625",
            refusal=refusal,
            step_s=0.00390625,
            named_ledgers={"rotor_energy"},
            all_ledgers=FLOOR_LEDGERS,
            plants_reported_index=idx_pass,
        )
        self.assertEqual(ev_pass.outcome, "CAUGHT")

        # 0.6 ulp excess -> fails (> 0.5 ulp)
        rp_fail = res_printed + other_terms + Decimal("0.6") * ulp
        idx_fail = {
            ("P1", "P1 L2-0 h=0.00390625", "rotor_energy"): {
                Fraction(1, 256): (rp_fail, s_r, Decimal(0))
            }
        }
        ev_fail = evaluate_plant_stop_path(
            plant_id="P1",
            run_name="P1 L2-0 h=0.00390625",
            refusal=refusal,
            step_s=0.00390625,
            named_ledgers={"rotor_energy"},
            all_ledgers=FLOOR_LEDGERS,
            plants_reported_index=idx_fail,
        )
        self.assertEqual(ev_fail.outcome, "NOT_CAUGHT")

    # ------------------------------------------------------------------
    # T13: Every row of §4 table & EVERY individual provenance fault
    # ------------------------------------------------------------------
    def test_T13_section4_faults_and_all_provenance_faults(self) -> None:
        r_target = "L1-0 h=0.0625"

        # (A) Departing echo -> refused, 0 entries judged!
        t = copy.deepcopy(self.suite.tables)
        t[3][r_target]["inputs"]["temperature_K"] = 310.0
        rec, _ = self._score_mutated(t)
        self.assertTrue(rec["runs"][r_target]["departing_echo"])
        self.assertEqual(rec["runs"][r_target]["entry_count"], 0)
        self.assertEqual(rec["runs"][r_target]["verdict"], "INCONC")

        # (A2) P6 third-form echo (converted drag with per="rad_per_s") -> departing echo
        t = copy.deepcopy(self.suite.tables)
        h_drag = self.suite.inputs_data["worlds"]["H"]["rotor"]["drag"]["value"]
        t[3]["P6 H h=0.0625"]["inputs"]["rotor"]["drag"] = {
            "per": "rad_per_s",
            "value": h_drag / (2.0 * math.pi),
        }
        rec, _ = self._score_mutated(t)
        self.assertEqual(rec["plants"]["P6"]["outcome"], "UNSCORABLE")

        # (A3) ion.valence = 1.0 (float instead of int) on W4a -> NO fault!
        t = copy.deepcopy(self.suite.tables)
        t[4]["W4a h=0.03125"]["inputs"]["ion"]["valence"] = 1.0
        rec, _ = self._score_mutated(t)
        self.assertEqual(rec["runs"]["W4a h=0.03125"]["verdict"], "PASS")
        self.assertEqual(rec["runs"]["W4a h=0.03125"]["provenance_faults"], [])

        # (B) Every individual provenance fault -> run INCONC, readouts STILL judged (>0)!
        def check_prov_fault(
            label: str, mutator: Any, target: str = r_target, **kwargs: Any
        ) -> None:
            tm = copy.deepcopy(self.suite.tables)
            mutator(tm)
            rm, _ = self._score_mutated(tm, **kwargs)
            rv = rm["runs"][target]
            self.assertTrue(rv["provenance_faults"], f"{label}: expected provenance fault")
            self.assertGreater(rv["entry_count"], 0, f"{label}: readouts must still be judged")
            self.assertEqual(rv["verdict"], "INCONC", f"{label}: expected INCONC, got {rv}")

        check_prov_fault("incomplete source", lambda tm: tm[3][r_target]["source"].pop("machine"))
        check_prov_fault(
            "checkout_dirty",
            lambda tm: tm[3][r_target]["source"].__setitem__("checkout_dirty", True),
        )
        check_prov_fault(
            "missing record_sha256", lambda tm: tm[3][r_target].__setitem__("record_sha256", "")
        )
        check_prov_fault(
            "missing snapshot", lambda tm: tm[3][r_target]["source"].__setitem__("snapshot", "")
        )
        check_prov_fault(
            "wrong engine_revision",
            lambda tm: tm[3][r_target]["source"].__setitem__("engine_revision", "0" * 40),
        )
        check_prov_fault(
            "non-empty snapshot_patch",
            lambda tm: tm[3][r_target]["source"].__setitem__("snapshot_patch_sha256", "1" * 64),
        )
        check_prov_fault(
            "duplicate record_sha256",
            lambda tm: tm[3]["L2-0 h=0.0625"].__setitem__(
                "record_sha256", tm[3][r_target]["record_sha256"]
            ),
        )
        check_prov_fault(
            "host_patch on honest",
            lambda tm: tm[3][r_target].__setitem__(
                "host_patch", {"id": "P1", "change": "x", "sha256": "a" * 64}
            ),
        )
        check_prov_fault("departing world", lambda tm: tm[3][r_target].__setitem__("world", "L2-0"))
        check_prov_fault(
            "departing variant", lambda tm: tm[3][r_target].__setitem__("variant", "bogus")
        )
        check_prov_fault("departing plant", lambda tm: tm[3][r_target].__setitem__("plant", "P1"))
        check_prov_fault("departing steps", lambda tm: tm[3][r_target].__setitem__("steps", 999))
        # Departing restart metadata on support run: provenance fault on support run,
        # restart entries STILL formed and owned by twin W4a h=0.015625 (CRITERIA.md §8)!
        tm_rst = copy.deepcopy(self.suite.tables)
        tm_rst[4]["W4a h=0.015625 restart"]["restart"]["step_index"] = 999
        rm_rst, _ = self._score_mutated(tm_rst)
        self.assertTrue(rm_rst["runs"]["W4a h=0.015625 restart"]["provenance_faults"])
        self.assertEqual(rm_rst["runs"]["W4a h=0.015625"]["verdict"], "INCONC")
        self.assertGreater(
            len(_find_entries(rm_rst, run="W4a h=0.015625", check="C4.3", series="theta@restart")),
            0,
        )
        check_prov_fault(
            "departing ids", lambda tm: tm[3][r_target]["ids"].__setitem__("model", "wrong@1")
        )
        check_prov_fault(
            "departing step_s", lambda tm: tm[3][r_target].__setitem__("step_s", 0.125)
        )
        check_prov_fault(
            "departing seed", lambda tm: tm[6]["G6a"].__setitem__("seed", 12345), target="G6a"
        )

        # All 4 type-only echo departures (TABLE.md §4, T13)
        check_prov_fault(
            "int for bool", lambda tm: tm[3][r_target]["inputs"]["rotor"].__setitem__("turned", 1)
        )
        check_prov_fault(
            "bool for int", lambda tm: tm[3][r_target]["inputs"]["rotor"].__setitem__("count", True)
        )
        check_prov_fault(
            "bool for real (ion.valence: true)",
            lambda tm: tm[4]["W4a h=0.03125"]["inputs"]["ion"].__setitem__("valence", True),
            target="W4a h=0.03125",
        )
        check_prov_fault(
            "real for int-typed (lock value 0.0)",
            lambda tm: tm[3][r_target]["inputs"]["lock"][0].__setitem__(1, 0.0),
        )

        # Missing TABLE.md §3 key, non-increasing t, status/refusal mismatch
        check_prov_fault("missing TABLE.md §3 key", lambda tm: tm[3][r_target].pop("definition"))
        check_prov_fault(
            "t not strictly increasing",
            lambda tm: tm[3][r_target]["t"].__setitem__(2, tm[3][r_target]["t"][1]),
        )
        check_prov_fault(
            "completed with refusal",
            lambda tm: tm[3][r_target].__setitem__(
                "refusal", {"kind": "domain", "message": "x", "time_s": None}
            ),
        )
        # Refused without refusal -> provenance fault
        tm_rw = copy.deepcopy(self.suite.tables)
        tm_rw[3][r_target]["status"] = "refused"
        tm_rw[3][r_target]["refusal"] = None
        rm_rw, _ = self._score_mutated(tm_rw)
        self.assertTrue(rm_rw["runs"][r_target]["provenance_faults"])
        self.assertEqual(rm_rw["runs"][r_target]["verdict"], "INCONC")

        # Execution departing (missing X2, energy_check.other non-empty, wrong material tol)
        check_prov_fault(
            "missing X2", lambda tm: tm[3][r_target]["execution"].__setitem__("energy_check", None)
        )
        check_prov_fault(
            "energy_check.other non-empty",
            lambda tm: tm[3][r_target]["execution"]["energy_check"].__setitem__("other", {"k": 1}),
        )
        check_prov_fault(
            "wrong material_tolerance",
            lambda tm: tm[3][r_target]["execution"].__setitem__("material_tolerance_fmol", 1e-9),
        )

        # Same run name in two places across tables
        tm_dup = copy.deepcopy(self.suite.tables)
        tm_dup[5][r_target] = copy.deepcopy(tm_dup[3][r_target])
        rm_dup, _ = self._score_mutated(tm_dup)
        self.assertTrue(
            any("appears 2 times" in f for f in rm_dup["runs"][r_target]["provenance_faults"])
        )

        # Retry run outside table-retry/ (placed in table/table_arm4.json)
        tm_ro = copy.deepcopy(self.suite.tables)
        tm_ro[4]["W4a h=0.03125"]["series"]["V_PN"][-1] += 3.4e-5
        tm_ro[4]["W4a h=0.015625"]["series"]["V_PN"][-1] += 4.0e-6
        tm_ro[4]["W4a h=0.0078125"]["series"]["V_PN"][-1] += 1.0e-6
        retry_spec = {
            "name": "W4a h=0.00390625 retry",
            "arm": 4,
            "world": "W4a",
            "step": {"s": 0.00390625},
            "role": "judged",
            "variant": None,
            "plant": None,
            "energy_check": {"cap": 0.002},
            "seed": None,
            "is_retry": True,
        }
        ent_r = make_honest_entry(
            run_spec=retry_spec,
            world_block=self.suite.inputs_data["worlds"]["W4a"],
            ref_world=self.suite.refs[4]["worlds"]["W4a"],
        )
        ent_r["series"]["V_PN"][-1] += 2.5e-7
        tm_ro[4]["W4a h=0.00390625 retry"] = ent_r
        rm_ro, _ = self._score_mutated(tm_ro)
        self.assertTrue(
            any(
                "outside table-retry/" in f
                for f in rm_ro["runs"]["W4a h=0.00390625 retry"]["provenance_faults"]
            )
        )

        # Departing table kind, arm, units (each via raw_override)
        for field_name, bad_val in (
            ("kind", "rotary-load engine table, version 1"),
            ("arm", 99),
            ("units", {k: v for k, v in EXPECTED_UNITS_V2.items() if k != "gap"}),
        ):
            payload = {
                "kind": TABLE_KIND_V2,
                "arm": 3,
                "runs": self.suite.tables[3],
                "missing": [],
                "units": dict(EXPECTED_UNITS_V2),
            }
            payload[field_name] = bad_val
            rm_tbl, _ = self._score_mutated(raw_override={3: json.dumps(payload)})
            self.assertTrue(rm_tbl["runs"][r_target]["provenance_faults"], f"table {field_name}")
            self.assertGreater(rm_tbl["runs"][r_target]["entry_count"], 0)

        # Absent strings note, missing run entry, duplicate key & missing floor ledger
        rm_ns, _ = self._score_mutated(strings_missing=True)
        self.assertFalse(rm_ns["strings_note"]["valid"])
        self.assertTrue(rm_ns["runs"][r_target]["provenance_faults"])
        self.assertGreater(rm_ns["runs"][r_target]["entry_count"], 0)

        s_no_run = copy.deepcopy(self.suite.strings_data)
        s_no_run["runs"].pop(r_target)
        rm_nr, _ = self._score_mutated(strings_override=s_no_run)
        self.assertTrue(rm_nr["runs"][r_target]["provenance_faults"])

        s_no_led = copy.deepcopy(self.suite.strings_data)
        s_no_led["ledgers"].pop("dissipation")
        rm_nl, _ = self._score_mutated(strings_override=s_no_led)
        self.assertFalse(rm_nl["strings_note"]["valid"])
        self.assertTrue(rm_nl["runs"][r_target]["provenance_faults"])

        s_raw = json.dumps(self.suite.strings_data, indent=1)
        idx_r = s_raw.rfind('"revision"')
        s_dup = (
            s_raw[:idx_r]
            + f'"revision": "{self.suite.strings_data["revision"]}",\n '
            + s_raw[idx_r:]
        )
        rm_sd, _ = self._score_mutated(strings_override=s_dup)
        self.assertFalse(rm_sd["strings_note"]["valid"])
        self.assertTrue(rm_sd["runs"][r_target]["provenance_faults"])

        # (C) Other §4 rows: short series, non-finite leaf (completed -> FAIL, refused -> REFUSED),
        #     unknown refusal kind, missing/unregistered run, bad/missing SHA256SUMS,
        #     duplicate JSON key (every occurrence!), unparseable table, format-sample table!
        t_sh = copy.deepcopy(self.suite.tables)
        t_sh[3][r_target]["series"]["theta"] = t_sh[3][r_target]["series"]["theta"][:-1]
        rm_sh, _ = self._score_mutated(t_sh)
        self.assertEqual(
            _find_entries(rm_sh, run=r_target, series="theta", time_s=1.0)[0]["verdict"], "REFUSED"
        )
        self.assertEqual(rm_sh["runs"][r_target]["verdict"], "INCONC")

        t_nf = copy.deepcopy(self.suite.tables)
        t_nf[3][r_target]["series"]["theta"][-1] = float("nan")
        rm_nf, _ = self._score_mutated(t_nf)
        self.assertEqual(
            _find_entries(rm_nf, run=r_target, series="theta", time_s=1.0)[0]["verdict"], "FAIL"
        )
        self.assertEqual(rm_nf["runs"][r_target]["verdict"], "FAIL")

        t_uk = copy.deepcopy(self.suite.tables)
        t_uk[3][r_target]["status"] = "refused"
        t_uk[3][r_target]["refusal"] = {"kind": "mystery", "message": "oops", "time_s": None}
        rm_uk, _ = self._score_mutated(t_uk)
        self.assertEqual(rm_uk["runs"][r_target]["verdict"], "INCONC")
        self.assertTrue(rm_uk["runs"][r_target]["flags"])

        t_unreg = copy.deepcopy(self.suite.tables)
        t_unreg[3]["phantom-unregistered"] = copy.deepcopy(t_unreg[3][r_target])
        rm_unreg, _ = self._score_mutated(t_unreg)
        self.assertEqual(rm_unreg["arms"][3]["verdict"], "INCONC")
        self.assertTrue(rm_unreg["flags"])

        rm_badsum, _ = self._score_mutated(corrupt_sums_arm=3)
        self.assertTrue(rm_badsum["runs"][r_target]["provenance_faults"])
        self.assertGreater(rm_badsum["runs"][r_target]["entry_count"], 0)

        rm_nosum, _ = self._score_mutated(drop_sums=True)
        self.assertTrue(rm_nosum["runs"][r_target]["provenance_faults"])

        # Duplicate key in table: first occurrence FAILS theta, second PASSES -> fail MUST stand!
        t_good = copy.deepcopy(self.suite.tables[3])
        t_bad_entry = copy.deepcopy(t_good[r_target])
        t_bad_entry["series"]["theta"][-1] += 10.0
        raw_dup_runs = (
            '{"kind": '
            + json.dumps(TABLE_KIND_V2)
            + ', "arm": 3, "missing": [], "units": '
            + json.dumps(EXPECTED_UNITS_V2)
            + ', "runs": {'
            + json.dumps(r_target)
            + ": "
            + json.dumps(t_bad_entry)
            + ", "
            + ", ".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in t_good.items())
            + "}}"
        )
        rm_dupk, _ = self._score_mutated(raw_override={3: raw_dup_runs})
        self.assertTrue(rm_dupk["runs"][r_target]["provenance_faults"])
        self.assertEqual(rm_dupk["runs"][r_target]["verdict"], "FAIL")

        # Unparseable table
        rm_unp, _ = self._score_mutated(raw_override={3: "{broken json"})
        self.assertEqual(rm_unp["arms"][3]["verdict"], "INCONC")

        # Format-sample table -> refused, NOTHING judged (0 entries!)
        rm_fmt, _ = self._score_mutated(mark_format_sample_arm=3)
        self.assertEqual(rm_fmt["runs"][r_target]["entry_count"], 0)
        self.assertEqual(rm_fmt["arms"][3]["verdict"], "INCONC")

    # ------------------------------------------------------------------
    # T14: Engine constants note refusals (above ceiling incl. c_net, bad sha256)
    # ------------------------------------------------------------------
    def test_T14_engine_constants_refusals_and_ceiling_fallback(self) -> None:
        # 1) c_net > 1024 -> refused, ceilings used, Arms 3-5 INCONC, Arm 6 PASS!
        bad_c = copy.deepcopy(self.suite.constants_data)
        bad_c["c_net"] = 1025.0
        rec1, _ = self._score_mutated(constants_override=bad_c)
        self.assertFalse(rec1["constants_note"]["valid"])
        self.assertTrue(rec1["constants_note"]["used_ceilings"])
        for arm in (3, 4, 5):
            self.assertEqual(rec1["arms"][arm]["verdict"], "INCONC")
        self.assertEqual(rec1["arms"][6]["verdict"], "PASS")

        # 2) Valid constants values but sha256 departs from strings note -> refused, ceilings used
        bad_sha_c = copy.deepcopy(self.suite.constants_data)
        bad_sha_c["c_forward"] = 905.0
        rec2, _ = self._score_mutated(constants_override=bad_sha_c)
        self.assertFalse(rec2["constants_note"]["valid"])
        self.assertTrue(rec2["constants_note"]["used_ceilings"])
        self.assertEqual(rec2["arms"][3]["verdict"], "INCONC")

        # 3) Missing c_net key -> refused, fails still stand under ceilings!
        miss_c = copy.deepcopy(self.suite.constants_data)
        miss_c.pop("c_net")
        t_fail = copy.deepcopy(self.suite.tables)
        t_fail[3]["L1-0 h=0.0625"]["series"]["theta"][-1] += 1.0
        rec3, _ = self._score_mutated(t_fail, constants_override=miss_c)
        self.assertTrue(rec3["constants_note"]["used_ceilings"])
        self.assertEqual(rec3["arms"][3]["verdict"], "FAIL")

    # ------------------------------------------------------------------
    # T15: Class E bit-for-bit (1 ULP drift & swapped sign of zero on twin)
    # ------------------------------------------------------------------
    def test_T15_class_e_bit_for_bit(self) -> None:
        # 1) 1 ULP move inside W4a lock on theta -> C4.3 lock FAIL
        t1 = copy.deepcopy(self.suite.tables)
        ent4 = t1[4]["W4a h=0.03125"]
        idx_lk = ent4["t"].index(5.0)
        ent4["series"]["theta"][idx_lk] = math.nextafter(ent4["series"]["theta"][idx_lk], math.inf)
        rec1, _ = self._score_mutated(t1)
        self.assertEqual(
            _find_entries(rec1, run="W4a h=0.03125", check="C4.3", series="theta@lock", time_s=5.0)[
                0
            ]["verdict"],
            "FAIL",
        )

        # 2) Swapped sign of zero (+0.0 vs -0.0) on restart twin -> C4.3 restart FAIL
        t2 = copy.deepcopy(self.suite.tables)
        rst = t2[4]["W4a h=0.015625 restart"]
        idx_25 = rst["t"].index(2.5)
        rst["series"]["external_work"][idx_25] = -0.0
        rec2, _ = self._score_mutated(t2)
        self.assertEqual(
            _find_entries(
                rec2, run="W4a h=0.015625", check="C4.3", series="external_work@restart", time_s=2.5
            )[0]["verdict"],
            "FAIL",
        )

    # ------------------------------------------------------------------
    # T16: Every C0 refusal & the 3 accepted boundary cases
    # ------------------------------------------------------------------
    def test_T16_c0_all_refusals_and_accepted_boundaries(self) -> None:
        def check_c0(arm: int, mutator: Any, *, expect_accept: bool, label: str) -> None:
            with tempfile.TemporaryDirectory(prefix="rlv2_c0_") as tmp:
                rp = Path(tmp) / f"reference_arm{arm}.json"
                if callable(mutator):
                    data = copy.deepcopy(self.suite.refs[arm])
                    mutator(data)
                    rp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
                else:
                    rp.write_text(mutator, encoding="utf-8")
                res = verify_reference_file(rp, self.suite.inputs_path, expected_arm=arm)
                self.assertEqual(
                    res.accepted,
                    expect_accept,
                    f"{label}: expected accepted={expect_accept}, "
                    f"got {res.accepted} ({res.refusal_reasons})",
                )

        # 1) Class changed
        check_c0(
            3,
            lambda d: d["worlds"]["L1-0"]["series"]["theta"]["class"].__setitem__(0, "R"),
            expect_accept=False,
            label="class changed",
        )
        # 2) Class outside E, R, S, Z
        check_c0(
            3,
            lambda d: d["worlds"]["L1-0"]["series"]["theta"]["class"].__setitem__(1, "Q"),
            expect_accept=False,
            label="invalid class Q",
        )
        # 3) Non-E entry with zero scale
        check_c0(
            3,
            lambda d: d["worlds"]["L1-0"]["series"]["theta"]["scale"].__setitem__(1, "0"),
            expect_accept=False,
            label="non-E zero scale",
        )
        # 4) Scale multiplied by 2
        check_c0(
            3,
            lambda d: d["worlds"]["L1-0"]["series"]["theta"]["scale"].__setitem__(
                1, fmt_dec(Decimal(d["worlds"]["L1-0"]["series"]["theta"]["scale"][1]) * Decimal(2))
            ),
            expect_accept=False,
            label="scale x2",
        )
        # 5) rate_error coefficient multiplied by 2, and missing beta_net key
        check_c0(
            3,
            lambda d: d["cases"]["L1-0"]["segments"][0]["rate_error"]["theta"].__setitem__(
                "alpha",
                fmt_dec(
                    Decimal(d["cases"]["L1-0"]["segments"][0]["rate_error"]["theta"]["alpha"])
                    * Decimal(2)
                ),
            ),
            expect_accept=False,
            label="rate_error alpha x2",
        )
        check_c0(
            3,
            lambda d: d["cases"]["L1-0"]["segments"][0]["rate_error"]["population_work"].pop(
                "beta_net"
            ),
            expect_accept=False,
            label="missing beta_net key",
        )
        # 6) Cancelling coeff at stall S: off by 1e-20 -> REFUSED; off by 1e-40 -> ACCEPTED!
        s_seg = self.suite.refs[3]["cases"]["S"]["segments"][0]
        from .math_v2 import compute_rate_error_coeffs

        s_coeffs = compute_rate_error_coeffs(
            self.suite.inputs_data["worlds"]["S"],
            self.suite.inputs_data["worlds"]["S"]["torque_pN_nm"][0][1],
            s_seg,
        )
        kh_val, kh_mag = s_coeffs["kinetic_heat"]["alpha"]
        check_c0(
            3,
            lambda d: d["cases"]["S"]["segments"][0]["rate_error"]["kinetic_heat"].__setitem__(
                "alpha", fmt_dec(kh_val + Decimal("1e-20") * kh_mag, digits=55)
            ),
            expect_accept=False,
            label="cancelling coeff off by 1e-20",
        )
        check_c0(
            3,
            lambda d: d["cases"]["S"]["segments"][0]["rate_error"]["kinetic_heat"].__setitem__(
                "alpha", fmt_dec(kh_val + Decimal("1e-40") * kh_mag, digits=55)
            ),
            expect_accept=True,
            label="cancelling coeff off by 1e-40 (ACCEPTED)",
        )
        # 7) Top-level key removed
        check_c0(
            3, lambda d: d.pop("provenance"), expect_accept=False, label="top-level key removed"
        )
        # 8) Duplicate key in reference JSON
        raw3 = json.dumps(self.suite.refs[3], indent=1)
        idx_k = raw3.rfind('"arm"')
        raw3_dup = raw3[:idx_k] + '"arm": 3,\n ' + raw3[idx_k:]
        check_c0(3, raw3_dup, expect_accept=False, label="duplicate key")
        # 9) Wrong inputs_sha256
        check_c0(
            3,
            lambda d: d.__setitem__("inputs_sha256", "0" * 64),
            expect_accept=False,
            label="wrong inputs_sha256",
        )
        # 10) One check removed
        check_c0(3, lambda d: d["checks"].pop(), expect_accept=False, label="check removed")
        # 11) passes=true over failing residual > bound
        check_c0(
            3,
            lambda d: d["checks"][0].__setitem__("residual", "10"),
            expect_accept=False,
            label="passes true over residual > bound",
        )

        # 12) check failing with passes=false
        def _fail_chk(d: dict[str, Any]) -> None:
            d["checks"][0]["residual"] = "10"
            d["checks"][0]["passes"] = False

        check_c0(3, _fail_chk, expect_accept=False, label="check fails passes=false")
        # 13) Plant place removed, and P22 duplicated to 2 rows
        check_c0(
            3,
            lambda d: d.__setitem__("plants", [p for p in d["plants"] if p["plant"] != "P22"]),
            expect_accept=False,
            label="P22 removed",
        )
        check_c0(
            3,
            lambda d: d["plants"].append(
                copy.deepcopy(next(p for p in d["plants"] if p["plant"] == "P22"))
            ),
            expect_accept=False,
            label="P22 duplicated to 2 rows",
        )

        # 14) Margin restated > 10 over smaller distance / expected_tolerance
        def _restate_margin(d: dict[str, Any]) -> None:
            p1 = next(p for p in d["plants"] if p["plant"] == "P1")
            p1["distance"] = "5"
            p1["expected_tolerance"] = "1"
            p1["margin"] = "50"

        check_c0(3, _restate_margin, expect_accept=False, label="restated margin > 10 over ratio 5")

        # 15) E plant row with zero distance
        def _zero_e_dist(d: dict[str, Any]) -> None:
            p10 = next(p for p in d["plants"] if p["plant"] == "P10")
            p10["distance"] = "0"

        check_c0(3, _zero_e_dist, expect_accept=False, label="E plant zero distance")
        # 15b) P14 planted_order > 1.25, missing, or non-string -> C0 refusal
        def _p14_order_high(d: dict[str, Any]) -> None:
            p14 = next(p for p in d["plants"] if p["plant"] == "P14")
            p14["planted_order"] = "1.26"

        def _p14_order_float(d: dict[str, Any]) -> None:
            p14 = next(p for p in d["plants"] if p["plant"] == "P14")
            p14["planted_order"] = 1.0

        check_c0(4, _p14_order_high, expect_accept=False, label="P14 planted_order > 1.25")
        check_c0(4, _p14_order_float, expect_accept=False, label="P14 planted_order JSON float")

        # 16) Accuracy above bound
        check_c0(
            3,
            lambda d: d["worlds"]["L1-0"]["series"]["theta"]["accuracy"].__setitem__(1, "1e-20"),
            expect_accept=False,
            label="accuracy > 1e-38*scale",
        )
        # 17) Constant departing from LAWS.md §0
        check_c0(
            3,
            lambda d: d["constants"].__setitem__("n_f", "602214077"),
            expect_accept=False,
            label="bad constant",
        )
        # 18) cycle_one_way_gap_relative scale != 1 at t > 0
        check_c0(
            3,
            lambda d: d["worlds"]["L1-0"]["series"]["cycle_one_way_gap_relative"][
                "scale"
            ].__setitem__(1, "2"),
            expect_accept=False,
            label="gap scale != 1",
        )

        # Arm 4 C0 checks (items 18-24 & 2 accepted boundaries)
        check_c0(
            4,
            lambda d: d["cases"]["W4a"]["start"].__setitem__(
                "j_star",
                fmt_dec(
                    Decimal(d["cases"]["W4a"]["start"]["j_star"]) * (Decimal(1) + Decimal("1e-20"))
                ),
            ),
            expect_accept=False,
            label="Arm 4 start raised by 1e-20",
        )
        check_c0(
            4,
            lambda d: d["cases"]["W4a"]["max"].__setitem__(
                "j_star",
                fmt_dec(
                    Decimal(d["cases"]["W4a"]["max"]["j_star"]) * (Decimal(1) + Decimal("1e-20"))
                ),
            ),
            expect_accept=False,
            label="Arm 4 max.j_star raised by 1e-20 vs max_state",
        )
        check_c0(
            4,
            lambda d: d["cases"]["W4a"]["max_state"]["w"].__setitem__(
                "segment", 2
            ),  # segment 2 is lock [4.5, 5.5)
            expect_accept=False,
            label="Arm 4 max_state names locked segment",
        )
        check_c0(
            4,
            lambda d: d["cases"]["W4a"]["max_state"]["w"].__setitem__("m", "999.0"),
            expect_accept=False,
            label="Arm 4 max_state.m outside segment range",
        )

        # Arm 4 max.w below unlocked output |w*| (using another valid unlocked state with smaller w)
        def _low_max_w(d: dict[str, Any]) -> None:
            # Put max_state.w at m=0 segment 0 where w is much smaller than segment 1's torque w!
            from .math_v2 import compute_arm4_state_root

            r0 = compute_arm4_state_root(self.suite.inputs_data["worlds"]["W4a"], Decimal(0), 0.0)
            d["cases"]["W4a"]["max"]["w"] = fmt_dec(r0["w"])
            d["cases"]["W4a"]["max_state"]["w"] = {"m": "0", "segment": 0}

        check_c0(4, _low_max_w, expect_accept=False, label="Arm 4 max.w below unlocked output |w*|")
        check_c0(
            4,
            lambda d: d["cases"]["W4a"]["max"].__setitem__(
                "m_variation",
                fmt_dec(Decimal(d["cases"]["W4a"]["max"]["m_variation"]) * Decimal("1.1")),
            ),
            expect_accept=False,
            label="Arm 4 m_variation raised by 10%",
        )

        # Accepted boundary 2: max.w below what a lock output's torque would give
        # (during lock omega=0, tau=-54.5; C0 skips lock outputs so true unlocked max passes)
        check_c0(
            4,
            lambda _d: None,
            expect_accept=True,
            label="Arm 4 baseline accepted (lock outputs excluded)",
        )

        # Accepted boundary 3: max attained on an output published 1 ulp40 below output value
        def _minus_1_ulp40(d: dict[str, Any]) -> None:
            with localcontext() as ctx:
                ctx.prec = CALC_PREC
                v = Decimal(d["cases"]["W4a"]["max"]["w"])
                u40 = Decimal(10) ** (v.adjusted() - 39)
                d["cases"]["W4a"]["max"]["w"] = fmt_dec(v - u40, digits=42)

        check_c0(
            4, _minus_1_ulp40, expect_accept=True, label="Arm 4 max 1 ulp40 below output (ACCEPTED)"
        )

    # ------------------------------------------------------------------
    # T17: Arm 6 C6.3 band (4.5, 6] owes retry & recomputed over 2M lanes passes
    # ------------------------------------------------------------------
    def test_T17_arm6_band_retry_2m_lanes(self) -> None:
        t = copy.deepcopy(self.suite.tables)
        reg_b = self.suite.refs[6]["register"]["G6b"]
        m_lanes = 2048
        mu_p = float(Decimal(reg_b["mu_plus"]))
        se_p = math.sqrt(mu_p / m_lanes)

        # Draw G6b forward lanes so z_mean sits cleanly in (4.5, 6.0] (target ~ +5.2 SE)
        base_fwd = list(t[6]["G6b"]["lanes"]["forward"])
        cur_mean = sum(base_fwd) / m_lanes
        target_mean = mu_p + 5.2 * se_p
        delta_total = round((target_mean - cur_mean) * m_lanes)
        # Distribute +1 across lanes evenly (preserving spread!)
        step_dir = 1 if delta_total > 0 else -1
        for k in range(abs(delta_total)):
            base_fwd[k % m_lanes] += step_dir
        t[6]["G6b"]["lanes"]["forward"] = base_fwd
        # Re-sync dependent E/R arrays so only Z is in band
        rev = t[6]["G6b"]["lanes"]["reverse"]
        st = t[6]["G6b"]["lanes"]["start"]
        nu = [f - r for f, r in zip(base_fwd, rev, strict=True)]
        t[6]["G6b"]["lanes"]["final"] = [(s + n) % 3 for s, n in zip(st, nu, strict=True)]
        t[6]["G6b"]["lanes"]["supplied_drive_hi"] = list(nu)
        t[6]["G6b"]["lanes"]["supplied_load_lo"] = list(nu)
        t[6]["G6b"]["lanes"]["supplied_drive_lo"] = [-n for n in nu]
        t[6]["G6b"]["lanes"]["supplied_load_hi"] = [-n for n in nu]
        t[6]["G6b"]["lanes"]["reservoir_work"] = [0.0] * m_lanes
        t[6]["G6b"]["lanes"]["heat"] = [0.0] * m_lanes

        rec1, ro1 = self._score_mutated(t, write_retry_owed=True)
        e_fm = _find_entries(rec1, run="G6b", check="C6.3", series="forward_mean")[0]
        self.assertEqual(e_fm["verdict"], "INCONC")
        self.assertTrue(e_fm["owed_retry"])
        assert ro1 is not None
        self.assertEqual(ro1["runs"], ["G6b retry"])

        # Supply honest retry run (exact Poisson(mu_p), bringing combined 2M mean below 4.5 SE)
        retry_spec = {
            "name": "G6b retry",
            "arm": 6,
            "world": "G6b",
            "step": None,
            "role": "judged",
            "variant": None,
            "plant": None,
            "energy_check": None,
            "seed": self.suite.inputs_data["retry"]["arm6_seeds"]["G6b"],
            "is_retry": True,
        }
        ent_retry = make_honest_entry(
            run_spec=retry_spec,
            world_block=self.suite.inputs_data["worlds"]["G6b"],
            ref_reg=reg_b,
        )
        rec2, _ = self._score_mutated(t, retry_tables={6: {"G6b retry": ent_retry}})
        z2m = _find_entries(rec2, run="G6b", check="C6.3")
        self.assertTrue(all(e["is_retry"] and e["lanes_count"] == 2 * m_lanes for e in z2m))
        self.assertTrue(all(e["verdict"] == "PASS" for e in z2m), z2m)

    # ------------------------------------------------------------------
    # T18: §6.3 plant scoring outcomes + NEW P22 D453 blind-spot probe!
    # ------------------------------------------------------------------
    def test_T18_plant_scoring_outcomes_and_p22(self) -> None:
        # 1) Caught by named series (P2), stop M1+M2 (P1), P14, P22 -> baseline verified!
        rec_base, _ = self._score_mutated()
        self.assertEqual(rec_base["plants"]["P2"]["outcome"], "CAUGHT")
        self.assertEqual(rec_base["plants"]["P1"]["outcome"], "CAUGHT")
        self.assertEqual(rec_base["plants"]["P14"]["outcome"], "CAUGHT")
        self.assertEqual(rec_base["plants"]["P22"]["outcome"], "CAUGHT")

        # 2) Not caught: completing plant with every named series passing -> fails FR-62
        t_nc = copy.deepcopy(self.suite.tables)
        t_nc[3]["P2 Z-h h=0.0625"]["series"] = copy.deepcopy(t_nc[3]["Z-h h=0.0625"]["series"])
        rec_nc, _ = self._score_mutated(t_nc)
        self.assertEqual(rec_nc["plants"]["P2"]["outcome"], "NOT_CAUGHT")
        self.assertEqual(rec_nc["requests"]["FR-62"]["verdict"], "FAIL")

        # 3) Not caught: Z plant P21 at |z_L| <= 6 (match G6a to G6b lanes) -> fails FR-62
        #    Direct check via score_arm6_z_stats & also by substituting G6b lanes to match G6a ref!
        t_z = copy.deepcopy(self.suite.tables)
        t_z[6]["G6a"]["lanes"] = copy.deepcopy(t_z[6]["G6b"]["lanes"])
        rec_z, _ = self._score_mutated(t_z)
        self.assertEqual(rec_z["plants"]["P21"]["outcome"], "NOT_CAUGHT")
        self.assertEqual(rec_z["requests"]["FR-62"]["verdict"], "FAIL")

        # 4) One-step S plant (P7 on V_PN) strictly between retry tau' and first-triple tau:
        #    First get tau (first triple with q=3 -> big tau) vs retry tau' (much smaller!)
        t_s = copy.deepcopy(self.suite.tables)
        t_s[4]["W4a h=0.03125"]["series"]["V_PN"][-1] += 3.4e-5
        t_s[4]["W4a h=0.015625"]["series"]["V_PN"][-1] += 4.0e-6
        t_s[4]["W4a h=0.0078125"]["series"]["V_PN"][-1] += 1.0e-6
        # First triple: d2 = 3.0e-5, d1 = 3.0e-6 => est = 2.5e-6 => tau ≈ 7.5e-6.
        # Retry triple (h4=2.5e-7): d2'=3e-6, d1'=7.5e-7 => est'=2.5e-7 => tau' ~ 7.5e-7.
        # Choose P7 V_PN offset = 3.0e-6: strictly > tau' (~7.5e-7) AND strictly < tau (~7.5e-6)!
        p7_s = t_s[4]["P7 W4a h=0.0078125"]["series"]
        ref_vpn_last = float(
            Decimal(self.suite.refs[4]["worlds"]["W4a"]["series"]["V_PN"]["value"][-1])
        )
        p7_s["V_PN"] = [
            float(Decimal(v))
            for v in self.suite.refs[4]["worlds"]["W4a"]["series"]["V_PN"]["value"]
        ]
        p7_s["V_PN"][-1] = ref_vpn_last + 3.0e-6

        # Without retry (first triple tau ≈ 7.5e-6 > 3.0e-6) -> P7 V_PN NOT_CAUGHT!
        rec_no_retry, _ = self._score_mutated(t_s)
        self.assertEqual(rec_no_retry["plants"]["P7"]["outcome"], "NOT_CAUGHT")

        # With retry (retry tau' ≈ 7.5e-7 < 3.0e-6) -> P7 CAUGHT!
        retry_spec = {
            "name": "W4a h=0.00390625 retry",
            "arm": 4,
            "world": "W4a",
            "step": {"s": 0.00390625},
            "role": "judged",
            "variant": None,
            "plant": None,
            "energy_check": {"cap": 0.002},
            "seed": None,
            "is_retry": True,
        }
        ent_h4 = make_honest_entry(
            run_spec=retry_spec,
            world_block=self.suite.inputs_data["worlds"]["W4a"],
            ref_world=self.suite.refs[4]["worlds"]["W4a"],
        )
        ent_h4["series"]["V_PN"][-1] += 2.5e-7
        rec_with_retry, _ = self._score_mutated(
            t_s, retry_tables={4: {"W4a h=0.00390625 retry": ent_h4}}
        )
        self.assertEqual(rec_with_retry["plants"]["P7"]["outcome"], "CAUGHT")

        # 5) Unscorable: honest run refused -> plant UNSCORABLE
        t_hr = copy.deepcopy(self.suite.tables)
        t_hr[3]["Z-h h=0.0625"]["status"] = "refused"
        t_hr[3]["Z-h h=0.0625"]["refusal"] = {"kind": "domain", "message": "dom", "time_s": None}
        rec_hr, _ = self._score_mutated(t_hr)
        self.assertEqual(rec_hr["plants"]["P2"]["outcome"], "UNSCORABLE")

        # 6) Unscorable: plant run refused harness with no clause
        t_ph = copy.deepcopy(self.suite.tables)
        t_ph[3]["P2 Z-h h=0.0625"]["status"] = "refused"
        t_ph[3]["P2 Z-h h=0.0625"]["refusal"] = {
            "kind": "harness",
            "message": "oom",
            "time_s": None,
        }
        rec_ph, _ = self._score_mutated(t_ph)
        self.assertEqual(rec_ph["plants"]["P2"]["outcome"], "UNSCORABLE")

        # 7) Plant run with provenance fault: CAUGHT -> UNSCORABLE, NOT_CAUGHT -> stands!
        t_pf1 = copy.deepcopy(self.suite.tables)
        t_pf1[3]["P2 Z-h h=0.0625"]["source"]["checkout_dirty"] = True
        rec_pf1, _ = self._score_mutated(t_pf1)
        self.assertEqual(rec_pf1["plants"]["P2"]["outcome"], "UNSCORABLE")

        t_pf2 = copy.deepcopy(t_nc)
        t_pf2[3]["P2 Z-h h=0.0625"]["source"]["checkout_dirty"] = True
        rec_pf2, _ = self._score_mutated(t_pf2)
        self.assertEqual(rec_pf2["plants"]["P2"]["outcome"], "NOT_CAUGHT")

        # 8) P22 D453 blind-spot probe:
        #    (a) gap PASSES C3.1 -> NOT_CAUGHT (fails FR-62)
        t_p22a = copy.deepcopy(self.suite.tables)
        t_p22a[3]["P22 SR-h h=0.00390625"]["series"]["cycle_one_way_gap_relative"] = [0.0] * len(
            t_p22a[3]["P22 SR-h h=0.00390625"]["t"]
        )
        rec_p22a, _ = self._score_mutated(t_p22a)
        self.assertEqual(rec_p22a["plants"]["P22"]["outcome"], "NOT_CAUGHT")
        self.assertEqual(rec_p22a["requests"]["FR-62"]["verdict"], "FAIL")

        #    (b) gap FAILS C3.1, BUT forward also FAILS C3.1 -> NOT_CAUGHT (fails FR-62)
        t_p22b = copy.deepcopy(self.suite.tables)
        t_p22b[3]["P22 SR-h h=0.00390625"]["series"]["forward"][-1] += 1.0
        rec_p22b, _ = self._score_mutated(t_p22b)
        self.assertEqual(rec_p22b["plants"]["P22"]["outcome"], "NOT_CAUGHT")
        self.assertEqual(rec_p22b["requests"]["FR-62"]["verdict"], "FAIL")

        #    (c) gap FAILS C3.1, BUT reverse also FAILS C3.1 -> NOT_CAUGHT (fails FR-62)
        t_p22c = copy.deepcopy(self.suite.tables)
        t_p22c[3]["P22 SR-h h=0.00390625"]["series"]["reverse"][-1] += 1.0
        rec_p22c, _ = self._score_mutated(t_p22c)
        self.assertEqual(rec_p22c["plants"]["P22"]["outcome"], "NOT_CAUGHT")
        self.assertEqual(rec_p22c["requests"]["FR-62"]["verdict"], "FAIL")

    # ------------------------------------------------------------------
    # T19 (NEW v2): Clamp premise >= 0.5 -> INCONC; missing/NaN/-1e-6 -> REFUSED (owed=False)
    # ------------------------------------------------------------------
    def test_T19_clamp_premise_ge05_negative_and_missing_gap(self) -> None:
        # (a) gap = 0.5 on passing forward & reverse (Arms 3-5) -> INCONC, owed=False in Arm 4!
        t_half = copy.deepcopy(self.suite.tables)
        t_half[3]["L1-0 h=0.0625"]["series"]["cycle_one_way_gap_relative"][-1] = 0.5
        for rn in ("W4a h=0.03125", "W4a h=0.015625", "W4a h=0.0078125"):
            t_half[4][rn]["series"]["cycle_one_way_gap_relative"][-1] = 0.5
        t_half[5]["T5c h=0.015625"]["series"]["cycle_one_way_gap_relative"][-1] = 0.5
        rec_h, ro_h = self._score_mutated(t_half, write_retry_owed=True)

        for s in ("forward", "reverse"):
            e3 = _find_entries(rec_h, run="L1-0 h=0.0625", check="C3.1", series=s, time_s=1.0)[0]
            e4 = _find_entries(rec_h, check="C4.1", series=s)[0]
            e5 = _find_entries(rec_h, run="T5c h=0.015625", check="C5.1", series=s, time_s=4.0)[0]
            self.assertEqual(e3["verdict"], "INCONC", e3)
            self.assertEqual(e4["verdict"], "INCONC", e4)
            self.assertFalse(e4["owed_retry"], "Arm 4 clamp violation MUST NOT owe retry")
            self.assertEqual(e5["verdict"], "INCONC", e5)
        assert ro_h is not None
        self.assertNotIn("W4a h=0.00390625 retry", ro_h["runs"])

        # (a2) Even when forward/reverse have q=3 order-inconclusive (would otherwise owe retry),
        #      gap=0.5 suppresses owed_retry to False!
        t_half_q3 = copy.deepcopy(t_half)
        for rn, fac in (
            ("W4a h=0.03125", 8.0),
            ("W4a h=0.015625", 1.0),
            ("W4a h=0.0078125", 0.125),
        ):
            t_half_q3[4][rn]["series"]["forward"][-1] += fac * 1e-8
            t_half_q3[4][rn]["series"]["reverse"][-1] += fac * 1e-8
        rec_hq3, ro_hq3 = self._score_mutated(t_half_q3, write_retry_owed=True)
        for s in ("forward", "reverse"):
            e4 = _find_entries(rec_hq3, check="C4.1", series=s)[0]
            self.assertEqual(e4["verdict"], "INCONC", e4)
            self.assertFalse(e4["owed_retry"])
        assert ro_hq3 is not None
        self.assertNotIn("W4a h=0.00390625 retry", ro_hq3["runs"])

        # (b1) Negative gap (-1e-6) alongside positive rows (0.01) in Arm 4 -> REFUSED, owed=False!
        t_neg = copy.deepcopy(self.suite.tables)
        t_neg[3]["L1-0 h=0.0625"]["series"]["cycle_one_way_gap_relative"][-1] = -1e-6
        # In Arm 4, set all positive compare_s rows to +0.01 EXCEPT one row set to -1e-6!
        for rn in ("W4a h=0.03125", "W4a h=0.015625", "W4a h=0.0078125"):
            g4 = t_neg[4][rn]["series"]["cycle_one_way_gap_relative"]
            for i in range(1, len(g4)):
                g4[i] = 0.01
            g4[3] = -1e-6
        t_neg[5]["T5c h=0.015625"]["series"]["cycle_one_way_gap_relative"][-1] = -1e-6
        rec_n, ro_n = self._score_mutated(t_neg, write_retry_owed=True)
        for s in ("forward", "reverse"):
            self.assertEqual(
                _find_entries(rec_n, run="L1-0 h=0.0625", check="C3.1", series=s, time_s=1.0)[0][
                    "verdict"
                ],
                "REFUSED",
            )
            e4 = _find_entries(rec_n, check="C4.1", series=s)[0]
            self.assertEqual(e4["verdict"], "REFUSED", e4)
            self.assertFalse(e4["owed_retry"])
            self.assertEqual(
                _find_entries(rec_n, run="T5c h=0.015625", check="C5.1", series=s, time_s=4.0)[0][
                    "verdict"
                ],
                "REFUSED",
            )
        assert ro_n is not None
        self.assertNotIn("W4a h=0.00390625 retry", ro_n["runs"])

        # (b2) NaN gap -> REFUSED, owed=False
        t_nan = copy.deepcopy(self.suite.tables)
        t_nan[3]["L1-0 h=0.0625"]["series"]["cycle_one_way_gap_relative"][-1] = float("nan")
        t_nan[4]["W4a h=0.0078125"]["series"]["cycle_one_way_gap_relative"][5] = float("nan")
        t_nan[5]["T5c h=0.015625"]["series"]["cycle_one_way_gap_relative"][-1] = float("nan")
        rec_nan, _ = self._score_mutated(t_nan)
        for s in ("forward", "reverse"):
            self.assertEqual(
                _find_entries(rec_nan, run="L1-0 h=0.0625", check="C3.1", series=s, time_s=1.0)[0][
                    "verdict"
                ],
                "REFUSED",
            )
            e4 = _find_entries(rec_nan, check="C4.1", series=s)[0]
            self.assertEqual(e4["verdict"], "REFUSED")
            self.assertFalse(e4["owed_retry"])
            self.assertEqual(
                _find_entries(rec_nan, run="T5c h=0.015625", check="C5.1", series=s, time_s=4.0)[0][
                    "verdict"
                ],
                "REFUSED",
            )

        # (b3) Missing cycle_one_way_gap_relative -> REFUSED, owed=False
        t_miss = copy.deepcopy(self.suite.tables)
        t_miss[3]["L1-0 h=0.0625"]["series"].pop("cycle_one_way_gap_relative")
        t_miss[4]["W4a h=0.0078125"]["series"].pop("cycle_one_way_gap_relative")
        t_miss[5]["T5c h=0.015625"]["series"].pop("cycle_one_way_gap_relative")
        rec_m, _ = self._score_mutated(t_miss)
        for s in ("forward", "reverse"):
            self.assertEqual(
                _find_entries(rec_m, run="L1-0 h=0.0625", check="C3.1", series=s, time_s=1.0)[0][
                    "verdict"
                ],
                "REFUSED",
            )
            e4 = _find_entries(rec_m, check="C4.1", series=s)[0]
            self.assertEqual(e4["verdict"], "REFUSED")
            self.assertFalse(e4["owed_retry"])
            self.assertEqual(
                _find_entries(rec_m, run="T5c h=0.015625", check="C5.1", series=s, time_s=4.0)[0][
                    "verdict"
                ],
                "REFUSED",
            )

    # ------------------------------------------------------------------
    # T20 (NEW v2): FAIL strictly dominates clamp premise across Arms 3, 4, and 5
    # ------------------------------------------------------------------
    def test_T20_fail_strictly_dominates_clamp_premise(self) -> None:
        bad_gap_modes = (
            ("gap_0.6", 0.6),
            ("gap_2.0", 2.0),
            ("gap_neg", -1e-6),
            ("gap_nan", float("nan")),
            ("gap_missing", None),
        )
        for label, gval in bad_gap_modes:
            t = copy.deepcopy(self.suite.tables)
            # Make forward and reverse FAIL their tolerances in Arms 3, 4, and 5!
            for s in ("forward", "reverse"):
                t[3]["L1-0 h=0.0625"]["series"][s][-1] += 1.0
                t[4]["W4a h=0.0078125"]["series"][s][-1] += 1.0
                t[4]["W4a h=0.015625"]["series"][s][-1] += 1.0
                t[4]["W4a h=0.03125"]["series"][s][-1] += 1.0
                t[5]["T5c h=0.015625"]["series"][s][-1] += 1.0

            if gval is None:
                t[3]["L1-0 h=0.0625"]["series"].pop("cycle_one_way_gap_relative")
                t[4]["W4a h=0.0078125"]["series"].pop("cycle_one_way_gap_relative")
                t[5]["T5c h=0.015625"]["series"].pop("cycle_one_way_gap_relative")
            else:
                t[3]["L1-0 h=0.0625"]["series"]["cycle_one_way_gap_relative"][-1] = gval
                t[4]["W4a h=0.0078125"]["series"]["cycle_one_way_gap_relative"][-1] = gval
                t[5]["T5c h=0.015625"]["series"]["cycle_one_way_gap_relative"][-1] = gval

            rec, _ = self._score_mutated(t)
            for s in ("forward", "reverse"):
                self.assertEqual(
                    _find_entries(rec, run="L1-0 h=0.0625", check="C3.1", series=s, time_s=1.0)[0][
                        "verdict"
                    ],
                    "FAIL",
                    f"{label} Arm 3 {s} must stay FAIL",
                )
                self.assertEqual(
                    _find_entries(rec, check="C4.1", series=s)[0]["verdict"],
                    "FAIL",
                    f"{label} Arm 4 {s} must stay FAIL",
                )
                self.assertEqual(
                    _find_entries(rec, run="T5c h=0.015625", check="C5.1", series=s, time_s=4.0)[0][
                        "verdict"
                    ],
                    "FAIL",
                    f"{label} Arm 5 {s} must stay FAIL",
                )

    def test_21_rehearsal_fault_planter_all_pass(self) -> None:
        """Verify Stage 2 rehearsal fault planter catches every CRITERIA.md §4 injected fault."""
        with tempfile.TemporaryDirectory(prefix="rlv2_reh_") as tmp:
            troot = Path(tmp)
            # Combine arm3..6 tables into a single arm-0 rehearsal table & reference
            all_runs: dict[str, Any] = {}
            for a in (3, 4, 5, 6):
                all_runs.update(copy.deepcopy(self.suite.tables[a]))
            reh_tbl = {
                "kind": TABLE_KIND_V2,
                "arm": 0,
                "runs": all_runs,
                "missing": [],
                "units": dict(EXPECTED_UNITS_V2),
            }
            tpath = troot / "table_arm0.json"
            tpath.write_text(json.dumps(reh_tbl, indent=1) + "\n", encoding="utf-8")

            # Combine arm3..6 references into a single arm-0 reference
            comb_ref = copy.deepcopy(self.suite.refs[3])
            comb_ref["arm"] = 0
            for a in (4, 5, 6):
                comb_ref["worlds"].update(copy.deepcopy(self.suite.refs[a]["worlds"]))
                comb_ref["cases"].update(copy.deepcopy(self.suite.refs[a]["cases"]))
                comb_ref["register"].update(copy.deepcopy(self.suite.refs[a]["register"]))
                comb_ref["plants"].extend(copy.deepcopy(self.suite.refs[a]["plants"]))
                comb_ref["plants_reported"].extend(
                    copy.deepcopy(self.suite.refs[a]["plants_reported"])
                )
                comb_ref["planted_series"].update(
                    copy.deepcopy(self.suite.refs[a]["planted_series"])
                )
                for c in self.suite.refs[a]["checks"]:
                    if c["name"] not in ("8", "11"):
                        comb_ref["checks"].append(copy.deepcopy(c))
            rpath = troot / "reference_invented.json"
            rpath.write_text(json.dumps(comb_ref, indent=1) + "\n", encoding="utf-8")

            res = run_rehearsal_fault_planter(
                rehearsal_table_path=tpath,
                inputs_path=self.suite.inputs_path,
                ref_path=rpath,
                strings_path=self.suite.strings_path,
                constants_path=self.suite.constants_path,
                target_run="L1-0 h=0.0625",
            )
            self.assertTrue(res["all_passed"], json.dumps(res, indent=2))


if __name__ == "__main__":
    unittest.main()
