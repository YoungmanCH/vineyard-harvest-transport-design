"""cea08（圃場の条件: 反収）: 設定、反収の水準の中身、量と房の数、収穫の速さの合わせ込み、
動かして確かめる 3 つ（刻みの一致・足し算との一致・毎 tick の見張り）。

計画は CEA/experiments/projects/08-field-inputs/plan.md。期待値は計画書 §6.11 の手計算。
F12（15-sim-fixes/F12-single-row-rate-ref.md）で直した: 棚の房は反収を上げても 1 列。摘む速さは基準の水準の
圃場で合わせ、水準ごとの房の間の歩きの差は、そのまま 1 箱の時間に出る。
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from src.analysis.kappa import KappaCellAgg
from src.config.loader import load_report, load_setup, load_training_specs, setup_path
from src.config.schema import Cea02Setup, KappaReportSpec
from src.domain import geometry, layout
from src.domain.condition import Condition
from src.domain.models.field import Field
from src.domain.training import get_topology
from src.domain.units import build_units
from src.experiment.kappa_sweep import KappaRun
from src.experiment.records import check_columns
from src.sim_rt import runner
from src.sim_rt.policy import get_policy
from tests.test_cea02_milkrun import _real, _run_real
from tests.test_cea15_top_up import crate_too_heavy

EXP = "cea08_field_inputs"
EXP03 = "cea03_milkrun_sweep"
EXP07 = "cea07_crate_buffer"
GATE, GROUND = "predictive_adaptive_reject", "ground_oldest"

# 水準の名前の後ろ → 反収の倍率
FACTOR = {"": 1.0, "_y060": 0.6, "_y080": 0.8, "_y120": 1.2, "_y160": 1.6}
# 手計算（計画 §6.11.1・§6.11.2）: 仕立て → (反収 [kg/m^2], 1 株の量 [kg]（垣根は 1 面の 1 株）, 1 株の房の数,
#   房の列の数（F12: どの水準も 1）, S1 の総量 [kg], M3 の総量 [kg], S1 での房の間の歩き [s/kg])
HAND = {
    "overhead":      (1.6,  19.2,   38, 1, 3744.0, 15840.0, 0.202065733),
    "overhead_y060": (0.96, 11.52,  23, 1, 2246.4,  9504.0, 0.336341033),
    "overhead_y080": (1.28, 15.36,  31, 1, 2995.2, 12672.0, 0.252469158),
    "overhead_y120": (1.92, 23.04,  46, 1, 4492.8, 19008.0, 0.168446136),
    "overhead_y160": (2.56, 30.72,  61, 1, 5990.4, 25344.0, 0.126385434),
    "vsp":           (1.3,  2.4375,  5, 1, 3042.0, 12870.0, 0.792181129),
    "vsp_y060":      (0.78, 1.4625,  3, 1, 1825.2,  7722.0, 1.313644037),
    "vsp_y080":      (1.04, 1.95,    4, 1, 2433.6, 10296.0, 0.988353893),
    "vsp_y120":      (1.56, 2.925,   6, 1, 3650.4, 15444.0, 0.660983172),
    "vsp_y160":      (2.08, 3.9,     8, 1, 4867.2, 20592.0, 0.496517595),
}


def _cond(name: str, width: float, length: float, n: int) -> Condition:
    return Condition(name="t", scale="t", field=Field(width, length), N=n, R=1,
                     training=load_training_specs(EXP)[name])


# ===== 設定 =====
def test_setup_is_cea07_with_yield_levels_and_two_methods():
    s, ref = load_setup(EXP), load_setup(EXP07)
    assert isinstance(s, Cea02Setup)
    for part in ("conditions", "robot", "picker", "crate", "breaks"):
        assert getattr(s, part) == getattr(ref, part)                    # 区画・物理は 07 と同じ
    assert s.dispatch == ref.dispatch.model_copy(update={"second_robot": True}) and not ref.dispatch.second_robot   # 配車は、2 台めだけが違う（cea15 F19）
    assert (s.u_levels, s.harvest_modes, s.robot_speed_levels, s.base_speed) == (
        ref.u_levels, ref.harvest_modes, ref.robot_speed_levels, ref.base_speed)
    assert (s.kappa.levels, s.kappa.robots) == ([1, 5], [1, 2, 3])
    assert s.rt == ref.rt.model_copy(update={"n_reps": 2})               # 刻み 0.5 s・種 0 から・反復 2 回
    assert s.output_formats == ref.output_formats.model_copy(update={"figures_png": False})
    assert s.methods == [GATE, GROUND]
    assert s.trainings == [base + suffix for base in ("overhead", "vsp") for suffix in FACTOR]
    n = (len(s.conditions) * len(s.kappa.robots) * len(s.kappa.levels) * len(s.trainings)
         * len(s.methods) * s.rt.n_reps)
    assert n == 480                                                      # 2 × 3 × 2 × 10 × 2 × 2


def test_levels_change_only_the_yield():
    tr, ref = load_training_specs(EXP), load_training_specs(EXP03)
    stems = sorted(p.stem for p in (setup_path(EXP).parent / "training").glob("*.yaml"))
    assert stems == sorted(tr) == sorted(HAND)                           # ファイル名 = 名前。10 個
    assert {k: v.crop_yield for k, v in tr.items()} == {k: h[0] for k, h in HAND.items()}
    for base in ("overhead", "vsp"):
        assert tr[base] == ref[base]                                     # 基準の水準は 03 と同じ値
        for suffix, factor in FACTOR.items():
            got = tr[base + suffix]
            # 違うのは名前と反収と、摘む速さを合わせる基準の仕立て（F12。基準の水準は持たない）
            assert got == replace(ref[base], name=base + suffix, crop_yield=got.crop_yield,
                                  rate_ref=tr[base] if suffix else None)
            assert got.crop_yield == pytest.approx(ref[base].crop_yield * factor, rel=1e-12)


def test_report_columns_cover_cea03_and_cea07():
    report = load_report(EXP, KappaReportSpec)
    runs, cells = report.columns.runs, report.columns.cells
    check_columns({"runs": (runs, KappaRun), "cells": (cells, KappaCellAgg)})
    for other in (EXP03, EXP07):                         # 03・07 の列を全部含む（基準を 03・07 の runs.csv と比べる）
        ref = load_report(other, KappaReportSpec).columns
        assert set(ref.runs) <= set(runs) and set(ref.cells) <= set(cells)
    assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(runs + cells)   # 式の列は出さない
    assert report.viz_cells == [] and not load_setup(EXP).output_formats.figures_png


# ===== 量と房の数（シミュレーションは回さない。圃場を組むだけ） =====
@pytest.mark.parametrize("name", list(HAND))
def test_mass_and_bunches_match_the_hand_calculation(name):
    _yield, per_vine, n_bunch, n_cols, kg_s1, kg_m3, _walk = HAND[name]
    vsp = name.startswith("vsp")
    for (width, length, n), kg, n_vines, n_units in (
            ((60.0, 40.0, 8), kg_s1, 1248 if vsp else 195, 48 if vsp else 15),       # S1
            ((100.0, 100.0, 5), kg_m3, 5280 if vsp else 825, 80 if vsp else 25)):    # M3
        cond = _cond(name, width, length, n)
        lines = get_topology(cond.training.topology).vine_lines(cond)
        planting = layout.build_planting(cond, lines)
        assert len(planting.vines) == n_vines and len(build_units(planting, cond)) == n_units
        assert {len(v.bunches) for v in planting.vines} == {n_bunch}
        assert {len({b.x for b in v.bunches}) for v in planting.vines} == {n_cols}
        assert sum(b.mass for b in planting.vines[0].bunches) == pytest.approx(per_vine, rel=1e-12)
        assert sum(b.mass for b in planting.bunches) == pytest.approx(kg, rel=1e-9)   # 数万個の足し算の丸め


# ===== 収穫の速さ（F12）: 摘む速さは基準の水準の圃場で合わせる。1 kg を摘む時間 + 基準の水準の歩き = 3600 ÷ 70 s =====
@pytest.mark.parametrize("name", list(HAND))
def test_pick_rate_is_set_on_the_base_level(name):
    w = runner.build_world(_cond(name, 60.0, 40.0, 8), _real(0.0, 1, EXP), u=0.0, seed=0,
                           harvest_mode="adjacent")
    base = HAND[name.split("_")[0]][6]                                   # 基準の水準の、房の間の歩き [s/kg]
    assert w.walk_s_per_kg == pytest.approx(HAND[name][6], abs=5e-9)     # 予測が使う歩きは、この水準の圃場の値
    for p in w.pickers:
        assert 1.0 / p.rate_kg_s + base == pytest.approx(3600.0 / 70.0, abs=5e-9)
    if name in ("overhead", "vsp"):                                      # 基準の水準は 3.5 箱/h のまま（従来と同じ式）
        assert 1.0 / w.pickers[0].rate_kg_s + w.walk_s_per_kg == pytest.approx(3600.0 / 70.0, rel=1e-12)


# ===== 動かして確かめる 2: 足し算との一致（1 人が摘む。置き運用・ばらつきなし） =====
@pytest.mark.parametrize("name,width,crates,kg,t_done", [
    # 計画 §6.11.3（F12 で計算し直した）。収穫の終わり = 畝へ入る歩き + 単位を移る歩き
    #   + 総量 × (3600 ÷ 70 − 基準の水準の歩き + この水準の歩き) + 置く 10 s × 箱数
    ("overhead_y060", 4.0, 8, 149.76, 7804.714811),      # 2.662885 + 7722.051926 + 80
    ("overhead_y160", 4.0, 20, 399.36, 20710.902059),    # 2.611458 + 20508.290601 + 200
    ("vsp_y160", 2.5, 11, 202.8, 10482.018205),          # 1.472128 + 0.792356 + 10369.753721 + 110
    # 2 畝（畝を移る歩き 4 m）: 2.662885 + 5.063291 + 15444.103852 + 150
    ("overhead_y060", 8.0, 15, 299.52, 15601.830028),
])
def test_one_picker_matches_the_sum(name, width, crates, kg, t_done):
    phys = _real(0.0, 1, EXP)
    m = runner.run_condition(_cond(name, width, 40.0, 1), phys, get_policy(GROUND), 0.5,
                             phys.rt.max_time, u=0.0, seed=0, harvest_mode="adjacent")
    assert (m.total_crates, m.n_ground) == (crates, crates)
    assert m.wait_s == pytest.approx(0.0, abs=1e-9)
    assert m.delivered_kg == pytest.approx(kg, abs=1e-6)
    assert m.harvest_end_s == pytest.approx(t_done, abs=1e-3)


# ===== 動かして確かめる 1: 刻みの一致（反収のいちばん高い棚と、いちばん低い垣根。積載 5 箱） =====
@pytest.mark.parametrize("training", ["overhead_y160", "vsp_y060"])
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_dt05_matches_dt005_at_the_yield_extremes(training, method):
    _, a = _run_real(training, method, 5, 0.5, exp=EXP)
    _, b = _run_real(training, method, 5, 0.05, exp=EXP)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    if method == GROUND:                                                 # 07 と同じ基準
        assert abs(a.harvest_end_s - b.harvest_end_s) <= 1e-3 * b.harvest_end_s
        assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)
    else:                                                                # 02 と同じ基準
        assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)


# ===== 動かして確かめる 3: 毎 tick の見張り（同じ 2 つの水準。積載 5 箱） =====
@pytest.mark.parametrize("training,total_kg", [("overhead_y160", 2795.52),
                                               ("vsp_y060", 912.6)])
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_at_the_yield_extremes(training, total_kg, method):
    spec = load_training_specs(EXP)[training]
    rw = 30.0 / math.floor(30.0 / spec.row_spacing)
    h, vsp, bad, prev_p, prev_r = 40.0, spec.topology == "vsp", [], [], []

    def probe(w):
        now_p, now_r = [p.pos for p in w.pickers], [r.pos for r in w.robots]
        for a, b in zip(prev_p, now_p):
            if geometry.distance(a, b) > 0.79 * 1.0 + 1e-6:              # 歩く速さ × (刻み + 持ち越しの上限 0.5 s)
                bad.append(f"人が 1 tick に動きすぎた {a} {b}")
            if vsp and 0 < a[1] < h and 0 < b[1] < h and (
                    math.floor(a[0] / rw - 0.5) != math.floor(b[0] / rw - 0.5)):
                bad.append(f"人が畝の途中で樹冠を越えた {a} {b}")
        for a, b in zip(prev_r, now_r):
            if geometry.distance(a, b) > 0.5 * 0.5 + 1e-6:               # ロボットの速さ × 刻み
                bad.append(f"ロボットが 1 tick に動きすぎた {a} {b}")
        prev_p[:], prev_r[:] = now_p, now_r
        for x, y in now_p + now_r:
            if not (-1e-9 <= x <= 30.0 + 1e-9 and -1e-9 <= y <= h + 1e-9):
                bad.append(f"圃場の外に出た {(x, y)}")
        for who in range(len(w.pickers)):
            if crate_too_heavy(w, who):
                bad.append(f"箱が 20 kg を超えた {w.pickers[who].crate_kg}")
        for r in w.robots:
            if r.bin_count > 5:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if vsp and 0 < r.pos[1] < h and abs(r.pos[0] / rw - round(r.pos[0] / rw)) > 1e-6:
                bad.append(f"ロボットが通路の中心にいない {r.pos}")
        mass = sum(c.kg for c in w.ground) + sum(r.carrying_kg for r in w.robots) + w.delivered_kg
        if abs(mass - sum(p.carried_kg for p in w.pickers)) > 1e-6:
            bad.append("質量が合わない（手放した量 ≠ 畝 + 荷台 + 拠点）")

    w, m = _run_real(training, method, 5, 0.5, probe=probe, exp=EXP)
    assert bad == []
    assert w.delivered_kg == pytest.approx(total_kg, abs=1e-6)           # 届いた量 = 手計算の総量
    assert m.n_crates_eff == m.total_crates
    # 端数の箱は 1 人 1 つまで（4 人）。最後の房の残りを載せた箱（F17）も 1 人 1 つまで
    assert math.ceil(total_kg / 20.0) - 4 <= m.total_crates <= math.floor(total_kg / 20.0) + 4
    if method == GROUND:
        assert m.n_ground == m.total_crates and m.n_self == 0
    else:
        assert m.n_ground == 0
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
