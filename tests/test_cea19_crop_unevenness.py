"""cea19（収量のむら・熟し方で回を分ける）: 設定、実の付き方の値、房の除き方、摘む速さの合わせ方、
動かして確かめる 3 つ（足し算との一致・刻みの一致・毎 tick の見張り）。

計画は CEA/experiments/projects/19-crop-unevenness/plan.md。期待値は計画書 §6.11 の手計算。
"""
from __future__ import annotations

import math
import random
from collections import defaultdict

import pytest

from src.config.conditions import build_conditions
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea02Setup, ConditionSpec, KappaReportSpec
from src.domain import geometry, layout
from src.domain.condition import Condition, CropSpec
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.models.planting import Planting
from src.domain.models.vine import Vine
from src.domain.training import get_topology
from src.domain.units import build_units
from src.experiment.kappa_sweep import grid_setup
from src.sim_rt import engine, runner
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import metrics
from src.sim_rt.policy import get_policy
from tests.test_cea02_milkrun import _real
from tests.test_cea15_top_up import crate_too_heavy

EXP = "cea19_crop_unevenness"
EXP08 = "cea08_field_inputs"
GATE, GROUND = "predictive_adaptive_reject", "ground_oldest"
EVEN10, EVEN30 = CropSpec(loss=0.10), CropSpec(loss=0.30)
PATCH10, PATCH30 = CropSpec(0.10, 0.5, 0.5), CropSpec(0.30, 0.5, 0.5)
# 設定の名前の後ろ → 実の付き方
CROPS: dict[str, CropSpec | None] = {
    "": None, "even10": EVEN10, "patch10": PATCH10, "even30": EVEN30, "patch30": PATCH30,
    "p2a": CropSpec(passes=2, pass_no=1), "p2b": CropSpec(passes=2, pass_no=2),
    "p3a": CropSpec(passes=3, pass_no=1), "p3b": CropSpec(passes=3, pass_no=2),
    "p3c": CropSpec(passes=3, pass_no=3)}
FIELDS = {"S1": (60.0, 40.0, 8), "M3": (100.0, 100.0, 5)}
# 手計算（計画 §6.11.1）: (区画, 仕立て) → 房の数（全部, 10% を失った後, 30% を失った後, 2 回の 1 回分, 3 回の 1 回分）
COUNTS = {("S1", "overhead"): (7410, 6669, 5187, 3705, 2470), ("M3", "overhead"): (31350, 28215, 21945, 15675, 10450),
          ("S1", "vsp"): (6240, 5616, 4368, 3120, 2080), ("M3", "vsp"): (26400, 23760, 18480, 13200, 8800)}
BUNCH_KG = {"overhead": 19.2 / 38, "vsp": 2.4375 / 5}


def _cond(training: str, width: float, length: float, n: int, crop: CropSpec | None, r: int = 1) -> Condition:
    return Condition(name="t", scale="t", field=Field(width, length), N=n, R=r,
                     training=load_training_specs(EXP)[training], crop=crop)


def _full(cond: Condition) -> Planting:
    return layout.build_planting(cond, get_topology(cond.training.topology).vine_lines(cond))


# ===== 設定 =====
def test_setup_is_cea08_base_level_with_crop_conditions():
    s, ref = load_setup(EXP), load_setup(EXP08)
    assert isinstance(s, Cea02Setup)
    for part in ("kappa", "robot", "picker", "crate", "dispatch", "breaks", "rt", "output_formats"):
        assert getattr(s, part) == getattr(ref, part)                    # 物理・積載・台数・反復は 08 と同じ
    assert (s.u_levels, s.harvest_modes, s.robot_speed_levels, s.base_speed, s.methods) == (
        ref.u_levels, ref.harvest_modes, ref.robot_speed_levels, ref.base_speed, [GATE, GROUND])
    assert s.trainings == ["overhead", "vsp"]
    tr, tr08 = load_training_specs(EXP), load_training_specs(EXP08)
    assert tr == {k: tr08[k] for k in ("overhead", "vsp")}               # 仕立ての値は 08 の基準（= 03）と同じ
    by = {c.name: c for c in s.conditions}
    assert list(by) == [f + k for f in FIELDS for k in CROPS]            # 区画 2 × 実の付き方 10
    assert [by["S1"], by["M3"]] == ref.conditions                        # 基準の 2 つは 08 の区画そのもの
    blank = {"crop_loss": 0.0, "crop_row_spread": 0.0, "crop_vine_spread": 0.0, "crop_passes": 1, "crop_pass": 1}
    for name, c in by.items():                                           # 実の付き方のほかは、同じ区画と同じ値
        base = by[name[:2]]
        assert c.model_copy(update={"name": base.name, **blank}) == base
    assert not any("R" in name for name in by)                           # 台数の格子の名前（<区画>R<台数>）と紛れない
    n = (len(s.conditions) * len(s.kappa.robots) * len(s.kappa.levels) * len(s.trainings)
         * len(s.methods) * s.rt.n_reps)
    assert n == 960                                                      # 20 × 3 × 2 × 2 × 2 × 2


def test_report_columns_are_those_of_cea08():
    report, ref = load_report(EXP, KappaReportSpec), load_report(EXP08, KappaReportSpec)
    assert report.columns == ref.columns                                 # 基準の行を、08 の runs.csv と列ごとに比べる
    assert report.viz_cells == [] and not load_setup(EXP).output_formats.figures_png


# ===== 実の付き方の値（設定 → 条件） =====
def test_conditions_carry_the_crop_spec():
    s = grid_setup(load_setup(EXP))
    for training in ("overhead", "vsp"):
        conds = build_conditions(s, load_training_specs(EXP), training)
        for f in FIELDS:
            for key, crop in CROPS.items():
                for r in (1, 2, 3):
                    assert conds[f"{f}{key}R{r}"].crop == crop           # 基準は None。台数を変えても同じ


def test_invalid_crop_values_are_rejected():
    for bad in (dict(loss=1.0), dict(loss=-0.1), dict(), dict(loss=0.1, passes=2, pass_no=1),
                dict(row_spread=0.5), dict(loss=0.1, vine_spread=-0.1), dict(passes=2, pass_no=3),
                dict(passes=2, pass_no=0), dict(passes=2, pass_no=1, row_spread=0.5),
                dict(passes=2, pass_no=1, vine_spread=0.5)):
        with pytest.raises(ValueError):
            CropSpec(**bad)
    spec = dict(name="x", scale="t", width=60.0, length=40.0, pickers=8, robots=1)
    tr = load_training_specs(EXP)
    for bad in (dict(crop_row_spread=0.5), dict(crop_vine_spread=0.5), dict(crop_pass=2),
                dict(crop_loss=0.1, crop_passes=2)):
        s = load_setup(EXP).model_copy(update={"conditions": [ConditionSpec(**spec, **bad)]})
        with pytest.raises(ValueError):
            build_conditions(s, tr, "overhead")


def test_row_and_stock_spread_keep_their_order():
    """畝のばらつきと株のばらつきは、設定から条件まで入れ違わない（本番の設定は 2 つが同じ値なので、違う値で見る）。"""
    spec = ConditionSpec(name="x", scale="t", width=60.0, length=40.0, pickers=8, robots=1,
                         crop_loss=0.1, crop_row_spread=0.3, crop_vine_spread=0.7)
    s = load_setup(EXP).model_copy(update={"conditions": [spec]})
    crop = build_conditions(s, load_training_specs(EXP), "overhead")["x"].crop
    assert crop == CropSpec(loss=0.1, row_spread=0.3, vine_spread=0.7)


# ===== 房の除き方（シミュレーションは回さない。圃場を組むだけ） =====
def _rows(p: Planting, lanes: list[float]) -> list[int]:
    """樹（p.vines の順）ごとの、畝の番号（x がいちばん近い畝）。"""
    return [min(range(len(lanes)), key=lambda k: abs(lanes[k] - v.x)) for v in p.vines]


@pytest.mark.parametrize("field", list(FIELDS))
@pytest.mark.parametrize("training", ["overhead", "vsp"])
def test_thinned_bunch_counts_match_the_hand_calculation(field, training):
    width, length, n = FIELDS[field]
    cond = _cond(training, width, length, n, None)
    full = _full(cond)
    n_all, n10, n30, n_half, n_third = COUNTS[(field, training)]
    want = {"even10": n10, "patch10": n10, "even30": n30, "patch30": n30, "p2a": n_half, "p2b": n_half,
            "p3a": n_third, "p3b": n_third, "p3c": n_third}
    assert len(full.bunches) == n_all
    ids = {id(b): k for k, b in enumerate(full.bunches)}
    for key, n_kept in want.items():
        for seed in (0, 1):
            thin = layout.thin_planting(full, CROPS[key], seed)
            assert len(thin.bunches) == n_kept
            order = [ids[id(b)] for b in thin.bunches]                   # 残る房は元の房そのもの（位置・質量が同じ）
            assert order == sorted(order)                                # 順も元のまま
            assert thin.lane_xs == full.lane_xs and all(v.bunches for v in thin.vines)
            assert len(build_units(thin, cond)) == len(build_units(full, cond))   # 収穫の単位の数は変わらない
            assert sum(b.mass for b in thin.bunches) == pytest.approx(n_kept * BUNCH_KG[training], rel=1e-9)
            again = layout.thin_planting(full, CROPS[key], seed)
            assert again == thin                                         # 同じ種なら同じ圃場
        assert layout.thin_planting(full, CROPS[key], 0) != layout.thin_planting(full, CROPS[key], 1)
    assert layout.thin_planting(full, EVEN30, 0) != layout.thin_planting(full, PATCH30, 0)


@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("passes", [2, 3])
def test_passes_split_the_field_without_overlap(training, passes):
    full = _full(_cond(training, 60.0, 40.0, 8, None))
    parts = [layout.thin_planting(full, CropSpec(passes=passes, pass_no=k), 0) for k in range(1, passes + 1)]
    seen = [id(b) for part in parts for b in part.bunches]
    assert len(seen) == len(set(seen)) == len(full.bunches)              # 重ならず、合わせると元の圃場
    assert set(seen) == {id(b) for b in full.bunches}


def test_patchy_loss_is_uneven_across_rows_and_even_loss_is_not():
    """M3 の棚・30%（計画 §6.11.2）。畝ごとの失う割合の幅は、むらなしで 0.27〜0.33、むらありで 0.09〜0.64 の程度。"""
    cond = _cond("overhead", 100.0, 100.0, 5, None)
    full = _full(cond)

    def spread(crop: CropSpec) -> float:
        left = [len(u.bunches) / (33 * 38) for u in build_units(layout.thin_planting(full, crop, 0), cond)]
        return max(left) - min(left)

    assert spread(EVEN30) < 0.10 and spread(PATCH30) > 0.30


@pytest.mark.parametrize("training,rows,stocks,vines", [("overhead", 15, 195, 195), ("vsp", 24, 624, 1248)])
def test_loss_weights_are_per_row_and_per_stock(training, rows, stocks, vines):
    """失いやすさ = 畝の倍率 × 株の倍率。垣根は、同じ株の左右の面が同じ倍率（畝・株・樹の数は計画 §6.11.1）。"""
    full = _full(_cond(training, 60.0, 40.0, 8, None))
    lanes = sorted(full.lane_xs)
    row = _rows(full, lanes)
    assert (len(lanes), len(full.vines)) == (rows, vines)
    by_row = layout._loss_weights(full, CropSpec(0.3, 0.5, 0.0), random.Random(7))      # 畝のばらつきだけ
    assert len(set(by_row)) == rows                                                     # 畝が違えば違う倍率
    assert all(len({w for w, r in zip(by_row, row) if r == k}) == 1 for k in range(rows))   # 同じ畝は同じ倍率
    by_stock = layout._loss_weights(full, CropSpec(0.3, 0.0, 0.5), random.Random(7))    # 株のばらつきだけ
    groups: dict[tuple[int, float], set[float]] = defaultdict(set)
    for w, r, v in zip(by_stock, row, full.vines):
        groups[(r, v.y)].add(w)
    assert len(groups) == stocks and all(len(g) == 1 for g in groups.values())          # 同じ株（左右の面）は同じ倍率
    assert len(set(by_stock)) == stocks                                                 # 株が違えば違う倍率
    assert set(layout._loss_weights(full, EVEN30, random.Random(7))) == {1.0}           # ばらつき 0 は、どの樹も 1


def test_vsp_patchy_loss_matches_the_hand_calculation():
    """S1 の垣根・30%・むらあり・種 0（計画 §6.11.2）。別に書いた手順で数えた、畝ごとに残る房の数と、房が残る樹の数。

    株の倍率を左右の面で別々にすると、この数にならない。
    """
    full = _full(_cond("vsp", 60.0, 40.0, 8, None))
    thin = layout.thin_planting(full, PATCH30, 0)
    lanes = sorted(full.lane_xs)
    kept = [0] * len(lanes)
    for r, v in zip(_rows(thin, lanes), thin.vines):
        kept[r] += len(v.bunches)
    assert kept == [218, 186, 162, 146, 161, 154, 174, 185, 130, 215, 206, 199,
                    218, 192, 172, 198, 185, 198, 162, 195, 229, 211, 195, 77]
    assert len(thin.vines) == 1220                                       # 1,248 のうち、房が 1 つも残らない 28 を外した


def test_empty_column_is_rejected():
    one = (Bunch(0.0, 0.0, 0.5),)
    tiny = Planting((Vine(2.0, 1.0, one), Vine(6.0, 1.0, one)), (2.0, 6.0))
    with pytest.raises(ValueError):
        layout.thin_planting(tiny, CropSpec(loss=0.5), 0)                # 2 房のうち 1 房を失う → 1 列が空になる


def test_lost_count_is_rounded_half_to_even():
    """失う房の数 = round(割合 × 房の数)。0 になれば何も失わない。ちょうど x.5 は偶数へ（計画 §6.10.4）。"""
    four = tuple(Bunch(2.0, 0.1 * k, 0.5) for k in range(4))
    tiny = Planting((Vine(2.0, 1.0, four),), (2.0,))
    assert layout.thin_planting(tiny, CropSpec(loss=0.1), 0) == tiny                    # round(0.4) = 0
    assert layout.thin_planting(tiny, CropSpec(loss=0.125), 0) == tiny                  # round(0.5) = 0
    assert len(layout.thin_planting(tiny, CropSpec(loss=0.375), 0).bunches) == 2        # round(1.5) = 2


# ===== 同じ反復なら、運び方・台数に依らず同じ圃場。摘む速さは、房を除く前の圃場で合わせた値 =====
@pytest.mark.parametrize("key,walk_s_per_kg", [
    # 計画 §6.11.3（S1 の棚・種 0）。房を除いた後の、房の間の歩き [s/kg]
    ("", 0.202065733), ("even30", 0.288398417), ("patch30", 0.288169632), ("p3c", 0.602433683)])
def test_pick_rate_is_set_on_the_full_field(key, walk_s_per_kg):
    phys = _real(0.1, 1, EXP)
    worlds = [runner.build_world(_cond("overhead", 60.0, 40.0, 8, CROPS[key], r), phys, u=0.1, seed=0,
                                 harvest_mode="adjacent") for r in (1, 3)]
    base = runner.build_world(_cond("overhead", 60.0, 40.0, 8, None), phys, u=0.1, seed=0, harvest_mode="adjacent")
    for w in worlds:
        assert w.walk_s_per_kg == pytest.approx(walk_s_per_kg, abs=5e-9)   # 予測が使う歩きは、房を除いた後
        assert [p.rate_kg_s for p in w.pickers] == [p.rate_kg_s for p in base.pickers]   # 摘む速さは基準と同じ
        assert [u.bunches for u in w.board.units] == [u.bunches for u in worlds[0].board.units]   # 台数に依らない
    flat = runner.build_world(_cond("overhead", 60.0, 40.0, 8, CROPS[key]), _real(0.0, 1, EXP), u=0.0, seed=0,
                              harvest_mode="adjacent")
    for p in flat.pickers:                                               # 平均の人: 摘む 1 kg + 基準の歩き = 3600 ÷ 70 s
        assert 1.0 / p.rate_kg_s + 0.202065733 == pytest.approx(3600.0 / 70.0, abs=5e-9)


def test_crop_with_a_rate_ref_training_keeps_the_reference_rate():
    """基準の仕立て（rate_ref・F12）を持つ仕立てに実の付き方を重ねても、摘む速さは、基準の仕立ての、房を除く前の圃場の値。

    19 の設定には無い組み合わせ（08 の棚 1.6 倍の水準に、30% の被害を重ねて見る）。
    """
    tr, phys = load_training_specs(EXP08), _real(0.1, 1, EXP08)

    def world(training: str, crop: CropSpec | None):
        cond = Condition(name="t", scale="t", field=Field(60.0, 40.0), N=8, R=1, training=tr[training], crop=crop)
        return runner.build_world(cond, phys, u=0.1, seed=0, harvest_mode="adjacent")

    base, level, thin = world("overhead", None), world("overhead_y160", None), world("overhead_y160", EVEN30)
    rates = [p.rate_kg_s for p in base.pickers]
    assert [p.rate_kg_s for p in level.pickers] == rates and [p.rate_kg_s for p in thin.pickers] == rates
    assert thin.walk_s_per_kg > level.walk_s_per_kg                      # 予測が使う歩きは、房を除いた後（房の間が開く）


# ===== 動かして確かめる 2: 足し算との一致（1 人が摘む。置き運用・ばらつきなし・棚） =====
@pytest.mark.parametrize("width,seed,crop,crates,kg,t_done", [
    # 計画 §6.11.4。収穫の終わり = 歩き ÷ 0.79 + 総量 × (3600 ÷ 70 − 0.202065733) + 置く 10 s × 箱数
    (4.0, 0, EVEN30, 9, 174.821053, 9098.537553),                        # 1 畝。歩き 41.922065 m
    (4.0, 0, CropSpec(passes=3, pass_no=2), 5, 83.368421, 4373.738801),  # 1 畝。歩き 41.922065 m
    (8.0, 1, PATCH30, 18, 349.642105, 18199.408166),                     # 2 畝。歩き 85.687247 m
])
def test_one_picker_matches_the_sum(width, seed, crop, crates, kg, t_done):
    phys = _real(0.0, 1, EXP)
    m = runner.run_condition(_cond("overhead", width, 40.0, 1, crop), phys, get_policy(GROUND), 0.5,
                             phys.rt.max_time, u=0.0, seed=seed, harvest_mode="adjacent")
    assert (m.total_crates, m.n_ground) == (crates, crates)
    assert m.wait_s == pytest.approx(0.0, abs=1e-9)
    assert m.delivered_kg == pytest.approx(kg, abs=1e-6)
    assert m.harvest_end_s == pytest.approx(t_done, abs=1e-3)


def _run(training: str, method: str, dt: float, crop: CropSpec, probe=None):
    """30 × 40 m・4 人・1 台・積載 5 箱・ばらつき 0.1・種 0 で、crop の圃場を回す（tests.test_cea02_milkrun._run_real と同じ流れ）。"""
    phys = _real(0.1, 5, EXP)
    w = runner.build_world(_cond(training, 30.0, 40.0, 4, crop), phys, u=0.1, seed=0, harvest_mode="adjacent")
    c, erec, pol = Clock(dt=dt), CrateEventRecorder(), get_policy(method)
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < phys.rt.max_time:
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events)


# 動かして確かめる 1・3 に使う 2 つ: むらありで 30% を失った棚、3 回に分けた 3 回目の垣根
MOVING = [("overhead", PATCH30, 1223.242105), ("vsp", CropSpec(passes=3, pass_no=3), 507.0)]
# 動かして確かめる 3 だけに足す 1 つ: むらありで 30% を失った垣根（同じ株の左右の面が、同じ倍率で房を失った圃場）
WATCHED = MOVING + [("vsp", PATCH30, 1064.7)]


# ===== 動かして確かめる 1: 刻みの一致 =====
@pytest.mark.parametrize("training,crop,_kg", MOVING)
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_dt05_matches_dt005_on_thinned_fields(training, crop, _kg, method):
    _, a = _run(training, method, 0.5, crop)
    _, b = _run(training, method, 0.05, crop)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    if method == GROUND:                                                 # 07・08 と同じ基準
        assert abs(a.harvest_end_s - b.harvest_end_s) <= 1e-3 * b.harvest_end_s
        assert abs(a.dwell_mean_s - b.dwell_mean_s) <= max(0.5, 0.02 * b.dwell_mean_s)
    else:                                                                # 02・08 と同じ基準
        assert abs(a.mean_wait_s - b.mean_wait_s) <= max(0.5, 0.02 * b.mean_wait_s)


# ===== 動かして確かめる 3: 毎 tick の見張り（08 と同じ見張り） =====
@pytest.mark.parametrize("training,crop,total_kg", WATCHED)
@pytest.mark.parametrize("method", [GATE, GROUND])
def test_no_impossible_moves_on_thinned_fields(training, crop, total_kg, method):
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

    w, m = _run(training, method, 0.5, crop, probe=probe)
    assert bad == []
    assert w.delivered_kg == pytest.approx(total_kg, abs=1e-6)           # 届いた量 = 手計算の総量（残した房の量）
    assert m.n_crates_eff == m.total_crates
    # 端数の箱は 1 人 1 つまで（4 人）。最後の房の残りを載せた箱（F17）も 1 人 1 つまで
    assert math.ceil(total_kg / 20.0 - 1e-9) - 4 <= m.total_crates <= math.floor(total_kg / 20.0) + 4
    if method == GROUND:
        assert m.n_ground == m.total_crates and m.n_self == 0
    else:
        assert m.n_ground == 0
    for p in w.pickers:
        assert sum(p.phase_s.values()) == pytest.approx(m.makespan_s, abs=1e-6)
