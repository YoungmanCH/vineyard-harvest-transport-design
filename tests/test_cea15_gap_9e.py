"""15-4（すれ違いと混雑）の場面のテスト: 機械の確かめが無かった要件（読み手 daily-command-list-9e。2026-12-22）。

(w1) の初めに止める所・(w5) の場面・(w6)・(p1) の 2 台が並ぶ時・(p3) のずらす時間・(x1)〜(x4)・(e1)(e2)。
見える量（世界を組めるか・台と人の位置・相・荷役の残り・記録の 27 列・読んだ設定の値）だけで言う。
`w.traffic` の中は読まない。期待値は、計画書 §2 の要件の文と §3 の寸法から、手で計算した（docstring の式）。
値: side 0.3、人・箱から 0.5、台の間 0.5、枕地 4.0 m、摘む人の端 0.75・寄った人の端 0.40、20 kg の箱の端 0.364・
10 kg の箱の端 0.345、人の歩く速さ 0.79 m/s（1 tick に 0.395 m）、台 0.5 m/s（1 tick に 0.25 m）。
畝間 2.5 m の通路 2 は中心 x = 5.0・面 3.95 と 6.05。2.0 m は中心 4.0・面 3.2 と 4.8。拠点は (0, 0)。
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests import _world15 as W
from tests import _world15_more as M
from src.config.loader import load_setup, load_training_specs
from src.domain.condition import Condition, DepotSpec
from src.domain.models.field import Field
from src.domain.ports import PhysicsParams
from src.sim_rt import agents, kinematics, runner, traffic
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R, World

STOP = (ValueError, KeyError)                   # 設定の誤りとして止める（読む時・試行の初め）


def start(phys: PhysicsParams, training: str, r: int, method: str = W.GATE,
          cond: Condition | None = None) -> World:
    """試行の初め: 世界を組み、配車を確かめる所まで（土台の runner と同じ順）。使えない組は、ここまでに止まる。"""
    c = cond or W.cond(training, 8, r)
    w = runner.build_world(c, phys, u=0.0, seed=0, harvest_mode="adjacent")
    traffic.check_policy(w, get_policy(method))
    return w


# ===== (w1) 通路に入れない・枕地で曲がれない機体は、試行の初めに止める =====
@pytest.mark.parametrize("size, training, stops", [
    ((1.40, 1.0), "vsp_r20", False),            # 1.40 + 0.6 = 2.00 ≤ 2.0 → 入れる（畝間 2 m なら 1.4 m まで）
    ((1.41, 1.0), "vsp_r20", True),             # 1.41 + 0.6 = 2.01 > 2.0 → 止める
    ((1.41, 1.0), "vsp_r25", False),            # 2.01 ≤ 2.5 → 入れる
    ((1.32, 3.1), "vsp_r25", False),            # √(1.32² + 3.1²) = 3.369、+ 0.6 = 3.969 ≤ 4.0 → 曲がれる
    ((1.32, 3.2), "vsp_r25", True),             # √(1.32² + 3.2²) = 3.462、+ 0.6 = 4.062 > 4.0 → 止める
])
def test_w1_body_that_does_not_fit_is_stopped_at_the_start(size: tuple[float, float], training: str,
                                                          stops: bool) -> None:
    """(w1) 通路に入れる: w + 2 × 0.3 ≤ P。枕地で曲がれる: √(w² + L²) + 2 × 0.3 ≤ 枕地の幅 4.0。
    どちらかを満たさない機体は、設定の誤りとして試行の初めに止める。台は 1 台（(x3) に当たらない）。
    1.7424 + 9.61 = 11.3524 → 3.3693。1.7424 + 10.24 = 11.9824 → 3.4616。"""
    phys = W.phys_fix(1, size)
    if stops:
        with pytest.raises(STOP):
            start(phys, training, 1)
    else:
        assert len(start(phys, training, 1).robots) == 1


# ===== (w5) 横にいるとみなす範囲: 同時に入る組ごと =====
@pytest.mark.parametrize("gap, passes", [(2.2, True), (2.1, False)])
def test_w5_crates_on_both_sides_count_only_when_beside_at_once(gap: float, passes: bool) -> None:
    """標準 κ3（全幅 1.192・全長 1.128。横の範囲 1.128 ÷ 2 + 0.5 = 1.064）・畝間 2.5 m・台 1 台。
    左の面 (3.95, 10) と、右の面 (6.05, 10 + gap) に 20 kg の箱。台が入口 (5, 0) から (5, 30) へ走る。
    箱 1 つの横は通れる（0.864 + 1.192 + 0.3 = 2.356 ≤ 2.5）。両側の箱の間は通れない（1.728 + 1.192 = 2.92）。
    2 つの箱が同時に横の範囲に入る中心があるのは、差 ≤ 2 × 1.064 = 2.128 の時だけ（(w5)）。
    - 差 2.2 > 2.128: 同時に横にある所は無い。止まらずに走り、120 tick 目に 30 に着く（0.25 × 120）。
      人・箱で待った秒 0、0.5 m 取れずに通った箱 0。
    - 差 2.1 ≤ 2.128: 中心が 12.1 − 1.064 = 11.036 〜 10 + 1.064 = 11.064 の間で、両方が横に入る。
      箱だけで通れない組なので、そこは通らない: 中心は 11.036 に届かない（120 tick の間）。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 1)
    w.ground.append(W.crate(0, (3.95, 10.0)))
    w.ground.append(W.crate(1, (6.05, 10.0 + gap)))
    r = w.robots[0]
    r.pos = (5.0, 0.0)
    top = 0.0
    for n in range(1, 121):
        M.tick_all(w, [(0, (5.0, 30.0))], 0.25)
        if abs(r.pos[0] - 5.0) <= 1e-6:
            top = max(top, r.pos[1])
        if passes:
            assert W.at(r.pos, 5.0, 0.25 * n), n
    st = W.stats(w)
    assert st.n_forced_crate == 0
    if passes:
        assert (st.person_wait_s, st.n_person_waits) == (0.0, 0)
    else:
        assert top < 11.036, top


# ===== (w6)(e1) 機体の寸法・積める数は、設定に書いた値 =====
@pytest.mark.parametrize("body, width, length, kappa", [
    ("w038", 0.38, 0.53, 1), ("w060", 0.60, 0.89, 2), ("w132", 1.32, 2.023, 8)])
@pytest.mark.parametrize("crate, c_len, c_wid, c_hgt, kg", [
    ("kg10", 0.450, 0.345, 0.240, 10.0), ("kg20", 0.521, 0.364, 0.305, 20.0)])
def test_w6_e1_body_and_crate_come_from_the_setup(body: str, width: float, length: float, kappa: int,
                                                 crate: str, c_len: float, c_wid: float,
                                                 c_hgt: float, kg: float) -> None:
    """(w6) 機体の全幅・全長・回り方と、積める箱の数は、設定に書く。(e1) 混雑ありのかたまりの積載は、機体の表の
    積める数（その機体・その箱）で決まる。§3 の表: w038 = 0.38 × 0.53 m・1 箱、w060 = 0.60 × 0.89 m・2 箱、
    w132 = 1.32 × 2.023 m・8 箱（10 kg・20 kg とも同じ数）。どれもその場で回る。
    箱: 10 kg = 0.450 × 0.345 × 0.240 m、20 kg = 0.521 × 0.364 × 0.305 m。1 箱の量は 10・20 kg。"""
    phys = W.phys_real(body, crate)
    t = phys.traffic
    assert t is not None
    assert (t.vehicle.width, t.vehicle.length, t.vehicle.turn) == (width, length, "in_place")
    assert (t.crate.length, t.crate.width, t.crate.height) == (c_len, c_wid, c_hgt)
    assert phys.robot.bin_capacity == kappa and phys.crate.capacity == kg


# ===== (e2) 箱の種類を替えても、人が 1 時間に摘む量は変えない =====
@pytest.mark.parametrize("crate, per_hour", [("kg10", 7.0), ("kg20", 3.5)])
def test_e2_picking_rate_in_kg_does_not_change_with_the_crate(crate: str, per_hour: float) -> None:
    """(e2) 摘む速さは 70 kg/h のまま。箱/h は 3.5 × 20 ÷ 1 箱の量: 10 kg の箱で 7.0、20 kg の箱で 3.5。
    kg/s は 70 ÷ 3600 = 0.019444…。1 箱ごとの秒（交換・置く・積む・降ろす）は、箱によらず各 10 s。"""
    phys = W.phys_real("w060", crate)
    assert phys.picker.harvest_rate == pytest.approx(per_hour)
    assert kinematics.pick_rate(phys) * 3600.0 == pytest.approx(70.0)
    assert (phys.robot.exchange_time, phys.picker.drop_time, phys.robot.ground_load_time,
            phys.robot.unload_time_per_crate) == (10.0, 10.0, 10.0, 10.0)


# ===== (e1) 読む時に止める =====
def _setup_dict() -> dict[str, object]:
    """params/cea15_traffic/setup.yaml に書いた中身（作業フォルダから読む。読む時の型は load_setup の返す型）。"""
    with open(Path("params") / W.EXP / "setup.yaml", encoding="utf-8") as f:
        d = yaml.safe_load(f)
    assert isinstance(d, dict)
    return d


def test_e1_setup_reads_back_as_written() -> None:
    """下の 3 件の足場: 読んだ設定を書き出して、同じ型で読み直せる（ここが落ちる時は、下の 3 件は見ない）。"""
    s = load_setup(W.EXP)
    assert type(s).model_validate(_setup_dict()) == s


def test_e1_unknown_name_is_stopped_when_read() -> None:
    """(e1) 知らない名前（機体の表に無い機体・箱の表に無い箱）のかたまりは、読む時に止める。"""
    s = load_setup(W.EXP)
    for key, bad in (("body", "w999"), ("crate", "kg99")):
        d = _setup_dict()
        blocks = d["passing"]["blocks"]             # type: ignore[index]
        blocks[-1][key] = bad
        with pytest.raises(STOP):
            type(s).model_validate(d)


def test_e1_same_trial_written_twice_is_stopped_when_read() -> None:
    """(e1) 同じ試行を 2 度回す書き方（同じかたまりを 2 つ）は、読む時に止める。"""
    s = load_setup(W.EXP)
    d = _setup_dict()
    blocks = d["passing"]["blocks"]                 # type: ignore[index]
    blocks.append(dict(blocks[-1]))
    with pytest.raises(STOP):
        type(s).model_validate(d)


def test_e1_traffic_written_directly_is_stopped_when_read() -> None:
    """(e1) `traffic:` を直に書く設定は、読む時に止める（混雑は、かたまりが機体と箱から組む）。"""
    s = load_setup(W.EXP)
    d = _setup_dict()
    t = W.phys_real("w060", "kg20").traffic
    assert t is not None
    d["traffic"] = t.model_dump()
    with pytest.raises(STOP):
        type(s).model_validate(d)


# ===== (p1) 2 台が並ぶ時: 1 台の横なら入れて、並んだ 2 台の横には入れない =====
@pytest.mark.parametrize("cars, partner, goal_y", [
    (1, False, 10.0), (2, False, 10.0), (1, True, 9.5), (2, True, 9.5)])
def test_p1_person_does_not_enter_beside_two_vehicles_abreast(cars: int, partner: bool,
                                                             goal_y: float) -> None:
    """w038（0.38 × 0.53 m。横の範囲 0.765）・畝間 2.0 m。台が通路 2 の (4, 10) に止まっている（2 台の時は、
    2 台とも (4, 10)。2 台だけなら並べる: 2 × 0.38 + 1.1 = 1.86 ≤ 2.0）。人 1 が、左の面 (3.2, 7.0) から、
    次の房 goal_y へ歩く（1 tick に 0.395 m）。台の横の範囲は 10 ± 0.765 = 9.235〜10.765。
    - 1 台: 摘む人の横でも 1.25 + 0.38 + 0.3 = 1.93 ≤ 2.0。入れる。y = 10 へは 3 ÷ 0.395 = 7.6 → 8 tick 目に着く
      （7 tick 目は 7 + 7 × 0.395 = 9.765）。y = 9.5 へは 2.5 ÷ 0.395 = 6.3 → 7 tick 目に着く。待ち 0。
    - 2 台: (w7) 寄っても 0.9 + 0.38 + (0.38 + 0.5) + 0.3 = 2.46 > 2.0。入れない。横の範囲の手前 9.235 以下で
      待つ。5 tick 目に 7 + 5 × 0.395 = 8.975（次の 9.37 は範囲の中）。20 tick 後: 8.975 ≤ y ≤ 9.235。
      手前で待った秒は 7.0 s 以上（7〜20 tick 目の 14 tick。6 tick 目は、線まで詰めるかで 0.5 s の幅）。
    - 向かう相手（partner）: 1 台なら、0.5 m を取らずに近づいてよい（機体の真横も、1.0 − 0.19 = 0.81 ≥ 0.75 で
      入れる）。並ぶ台がいる時は、除かずに (w7) の幅で見るので、相手でも 9.235 以下で待つ。"""
    phys = W.phys_fix(1, M.W038)
    w = M.free_world(phys, "vsp_r20", 2)
    for rid in range(cars):
        W.enter(w, rid, (4.0, 10.0))
    if partner:
        w.robots[0].phase, w.robots[0].serving = R.TO_PICKUP, 1
    p = w.pickers[1]
    W.walker(w, 1, 3.2, [goal_y], 0.49, 0.0, phase=P.MOVING)
    p.pos = (3.2, 7.0)
    reach = 7 if goal_y < 10.0 else 8
    top = 7.0
    for n in range(1, 21):
        W.people_tick(w, phys, [1], n)
        top = max(top, p.pos[1])
        if cars == 1 and n == reach:
            assert W.at(p.pos, 3.2, goal_y)
            assert p.phase_s[P.YIELD] == 0.0 and W.stats(w).n_person_blocks == 0
            return
    assert cars == 2
    assert 8.975 - 1e-6 <= p.pos[1] <= top <= 9.235 + 1e-6, (p.pos, top)
    assert p.phase_s[P.YIELD] >= 7.0 - 1e-9 and W.stats(w).n_person_blocks >= 1


# ===== (p3) ずらした分の時間を、置く時間に足す =====
@pytest.mark.parametrize("y, shift", [(20.5, 1.628), (23.0, 0.0)])
def test_p3_shifted_drop_adds_the_walk_there_and_back(y: float, shift: float) -> None:
    """標準 κ3・畝間 2.5 m（横の範囲 × 2 = 2.128）。右の面 (6.05, 20) に箱。左の面 (3.95, y) の人 1 が、満杯の
    箱を置く（置き運用）。y = 20.5 は、向かいの箱から 2.128 m 以内なので、いちばん近い外 22.128 へずらす:
    22.128 − 20.5 = 1.628 m。置く時間 = 10 s + 行き（箱を運ぶ速さ 0.79 × 1.0）1.628 ÷ 0.79 = 2.061 s +
    帰り（空身 0.79）2.061 s = 14.122 s。置く所は、置けない区間の端のすぐ外（端から 1 mm まで）:
    22.128〜22.129。置く時間の余裕も、その 1 mm の往復の分だけ（2 × 0.001 ÷ 0.79 = 0.0025 s）。
    y = 23 は、2.128 m より離れているので、その場に置く: 10 s ちょうど。
    人の位置は変わらない（置いて戻る時間を、置く時間に足すだけ）。箱は、ずらした所にある。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = M.free_world(phys, "vsp_r25", 2)
    W.place(w, 1, (3.95, y), phase=P.WAITING)
    p = w.pickers[1]
    p.crate_kg = 20.0
    w.ground.append(W.crate(0, (6.05, 20.0)))
    traffic.begin_tick(w, 0.5)
    agents.start_drop(w, 1, phys)
    put = w.ground[-1].pos
    assert put[0] == pytest.approx(3.95) and y + shift - 1e-6 <= put[1] <= y + shift + 0.001 + 1e-6
    assert W.at(p.pos, 3.95, y)
    least = 10.0 + 2.0 * shift / 0.79
    most = least + (2.0 * 0.001 / 0.79 if shift > 0.0 else 0.0)
    assert least - 1e-6 <= p.busy_s <= most + 1e-6, p.busy_s


# ===== (x1) 混雑と合わせた動きを決めていない組は、試行の初めに止める =====
def test_x1_field_with_a_cross_aisle_is_stopped() -> None:
    """(x1) 横断用の通路のある圃場（畝の真ん中 y = 20 に 1 本）。同じ機体・同じ圃場で、通路が無ければ組める。"""
    phys = W.phys_fix(1, M.W038)
    assert start(phys, "vsp_r25", 1).traffic is not None
    with pytest.raises(STOP):
        start(phys, "vsp_r25", 1, cond=W.cond("vsp_r25", 8, 1, Field(W=60.0, H=40.0, aisles=(20.0,))))


def test_x1_moving_depot_can_start() -> None:
    """(x1) 拠点を動かす置き方（作業中の畝の前に置く）は、混雑と一緒に使える（cea15 F25-1。前は止めていた）。"""
    phys = W.phys_fix(1, M.W038)
    spec = load_training_specs(W.EXP)["vsp_r25"]
    c = Condition(name="t", scale="t", field=Field(W=60.0, H=40.0), N=8, R=1, training=spec,
                  depot=DepotSpec("row_end"))
    w = start(phys, "vsp_r25", 1, cond=c)
    assert w.traffic is not None and w.depot_run is not None


# ===== (x2) 置き運用で、地面の箱 1 つの横も通れない機体 =====
@pytest.mark.parametrize("crate, training, method, stops", [
    ("kg20", "vsp_r20", W.GROUND, True),        # 0.864 + 1.32 + 0.3 = 2.484 > 2.0
    ("kg10", "vsp_r20", W.GROUND, True),        # 0.845 + 1.32 + 0.3 = 2.465 > 2.0
    ("kg20", "vsp_r25", W.GROUND, False),       # 2.484 ≤ 2.5 → 回せる
    ("kg10", "vsp_r25", W.GROUND, False),       # 2.465 ≤ 2.5 → 回せる
    ("kg20", "vsp_r20", W.GATE, False),         # 置き運用でなければ、箱は置かれない → 回せる
])
def test_x2_ground_crates_with_a_body_that_cannot_pass_one_crate(crate: str, training: str,
                                                               method: str, stops: bool) -> None:
    """(x2) 幅 1.32 m・置き運用は、畝間 2.0 m では止める（箱 1 つの横: 箱の端 + 0.5 + 1.32 + 0.3）。
    畝間 2.5 m と、History-gate は止めない（§3 のかたまり 7〜10）。台は 1 台。"""
    phys = W.phys_real("w132", crate)
    if stops:
        with pytest.raises(STOP):
            start(phys, training, 1, method)
    else:
        assert start(phys, training, 1, method).traffic is not None


# ===== (x3) 2 台以上で、枕地で 2 台がすれ違えない機体 =====
@pytest.mark.parametrize("width, r, stops", [
    (1.50, 2, True),                            # 2 × 1.50 + 0.6 + 0.5 = 4.10 > 4.0
    (1.50, 1, False),                           # 1 台なら、すれ違わない
    (1.45, 2, False),                           # 2 × 1.45 + 1.1 = 4.00 ≤ 4.0
])
def test_x3_two_vehicles_that_cannot_pass_on_the_headland(width: float, r: int, stops: bool) -> None:
    """(x3) 枕地 4.0 m で 2 台がすれ違える: w + w + 2 × 0.3 + 0.5 ≤ 4.0。全長 1.0 m・畝間 2.5 m
    （通路には入れる: 1.50 + 0.6 = 2.1 ≤ 2.5。枕地で曲がれる: √(2.25 + 1) = 1.803、+ 0.6 = 2.403 ≤ 4.0）。"""
    phys = W.phys_fix(1, (width, 1.0))
    if stops:
        with pytest.raises(STOP):
            start(phys, "vsp_r25", r)
    else:
        assert len(start(phys, "vsp_r25", r).robots) == r


# ===== (x4) 棚 =====
@pytest.mark.parametrize("width, r, stops", [
    (1.50, 1, False),                           # 両側の摘む人: 0.8 + 1.50 + 0.8 = 3.10 ≤ 4.0。1 台
    (1.50, 2, True),                            # 2 台がすれ違えない: 2 × 1.50 + 1.1 = 4.10 > 4.0
    (2.50, 1, True),                            # 両側の摘む人: 0.8 + 2.50 + 0.8 = 4.10 > 4.0
    (2.40, 1, False),                           # 0.8 + 2.40 + 0.8 = 4.00 ≤ 4.0
])
def test_x4_overhead_trellis(width: float, r: int, stops: bool) -> None:
    """(x4) 棚（畝間 4.0 m。08 の overhead）で、2 台がすれ違えない機体（2 台以上の時）、両側の摘む人の横を
    動かずに通れない機体は、試行の初めに止める。棚では、人の外側の端は、人の幅の半分 0.3（(w3)）:
    片側に要る幅 0.3 + 0.5 = 0.8。全長 1.0 m（通路に入れる: 2.5 + 0.6 = 3.1 ≤ 4.0。枕地で曲がれる:
    √(6.25 + 1) = 2.693、+ 0.6 = 3.293 ≤ 4.0）。幅 1.50 m の 2 台は、枕地 4.0 m でもすれ違えないので、
    (x3) でも止まる（棚の畝間と枕地の幅が同じ 4.0 m のため、この値では 2 つを分けられない）。"""
    spec = load_training_specs("cea08_field_inputs")["overhead"]
    c = Condition(name="t", scale="t", field=Field(W=60.0, H=40.0), N=8, R=r, training=spec)
    phys = W.phys_fix(1, (width, 1.0))
    if stops:
        with pytest.raises(STOP):
            start(phys, "overhead", r, cond=c)
    else:
        assert len(start(phys, "overhead", r, cond=c).robots) == r


# ===== 足し（2026-12-23。66 の頼み: 1 度も通らなかった行のうち、見える量で言える物。書いただけで、回していない） =====
def test_k1_world_without_traffic_setting_has_no_congestion() -> None:
    """(k1) 混雑の設定（traffic:）を書かない世界は、混雑の状態を持たない。混雑の決まりは 1 つも働かない:
    混雑ありなら止める配車（追従 F1・F2。(x1)）も、止めない。記録の 27 列も無い。"""
    phys = W.phys_plain(3)
    c = W.cond("vsp_r25", 8, 1)
    w = runner.build_world(c, phys, u=0.0, seed=0, harvest_mode="adjacent")
    assert w.traffic is None
    assert traffic.make_state(phys, w, c) is None
    for method in ("follow_f1", "follow_f2", W.GROUND, W.GATE):
        traffic.check_policy(w, get_policy(method))
    assert traffic.stats(w) is None


@pytest.mark.parametrize("bump_at", [None, 10000])
def test_m3_no_progress_for_over_two_hours_marks_the_trial(bump_at: int | None) -> None:
    """(m3) 摘んだ量も、拠点に届いた量も、7,200 s を超えて進まなければ、印を付ける。刻み 0.5 s。
    だれも摘まず、台も動かない世界で、tick の頭だけを進める。7,200 s = 14,400 tick。
    - 進みが 1 度も無い: 14,400 tick 目（7,200 s。超えていない）は印なし。14,402 tick 目（7,201 s）は印あり
      （初めの量を控えるのが 0 tick 目か 1 tick 目かの 1 tick の幅を、14,401 を見ない事で外す）。
    - 10,000 tick 目の後に、人 1 の箱に 1 kg 入る（進み）: 数え直すので、14,402 tick 目は印なし。
      10,000 + 14,400 = 24,400 tick 目も印なし、24,402 tick 目に印あり。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 1)

    def run(upto: int, done: int) -> int:
        for _ in range(upto - done):
            traffic.begin_tick(w, 0.5)
        return upto

    if bump_at is None:
        n = run(14400, 0)
        assert W.stats(w).stalled is False
        run(14402, n)
        assert W.stats(w).stalled is True
        return
    n = run(bump_at, 0)
    w.pickers[1].crate_kg += 1.0
    n = run(14402, n)
    assert W.stats(w).stalled is False
    n = run(bump_at + 14400, n)
    assert W.stats(w).stalled is False
    run(bump_at + 14402, n)
    assert W.stats(w).stalled is True


@pytest.mark.parametrize("last, put_y, nowhere", [(38, 20.0, 1), (34, 36.128, 0)])
def test_p3_no_place_to_drop_is_counted_and_dropped_here(last: int, put_y: float, nowhere: int) -> None:
    """標準 κ3・畝間 2.5 m（箱と箱の間は通れない: 0.864 × 2 + 1.192 = 2.92。横の範囲 × 2 = 2.128）。台は通路に
    いない。右の面 6.05 に、箱を y = 2, 6, 10, …, last に 4 m おきに置く。左の面 (3.95, 20) の人 1 が箱を置く。
    向かいの箱から 2.128 m 以内には置けない: 箱ごとの置けない区間は y ± 2.128 で、隣と 0.256 m 重なる。
    - last = 38: 区間は −0.128〜40.128 を切れ目なく覆う。通路の中（0 < y < 40）に、置ける所が 1 つも無い →
      今の位置 (3.95, 20) に置き、「置ける所が無かった回数」1。ずらした回数 0・距離 0。
    - last = 34: 区間は −0.128〜36.128。置ける所は 36.128 より先だけ → いちばん近い 36.128 の 1 mm 外へ
      ずらす（36.128〜36.129）。ずらした回数 1・距離 16.128〜16.129 m。置ける所が無かった回数 0。"""
    w = M.free_world(W.phys_fix(3, W.STANDARD3), "vsp_r25", 2)
    W.place(w, 1, (3.95, 20.0), phase=P.WAITING)
    for cid, y in enumerate(range(2, last + 1, 4)):
        w.ground.append(W.crate(cid, (6.05, float(y))))
    traffic.begin_tick(w, 0.5)
    x, got = traffic.drop_pos(w, 1)
    st = W.stats(w)
    assert x == pytest.approx(3.95) and put_y - 1e-6 <= got <= put_y + (0.001 if nowhere == 0 else 0.0) + 1e-6
    assert (st.n_drop_nowhere, st.n_drop_shift) == (nowhere, 1 - nowhere)
    shift = put_y - 20.0
    assert shift - 1e-6 <= st.drop_shift_m <= shift + (0.001 if nowhere == 0 else 0.0) + 1e-6


def test_x4_overhead_people_are_not_judged_beside_the_vehicle() -> None:
    """(x4) 棚では、通路の中の判定をしない（働くのは拠点の待ちだけ）。棚・幅 1.50 × 全長 1.0 m・1 台（台は
    拠点 (0, 0)。横の範囲は 1.0 ÷ 2 + 0.5 = 1.0）。人 1 が (0.5, 1.0) から、台の真横の房 (0.5, 0.2) へ歩く
    （垣根なら横の範囲の中へ寄る歩き）→ 止めない。(0.5, 0.3) で箱を置く人も、その場に置く（ずらさない）。
    人が手前で待った回数 0、ずらした回数 0、置ける所が無かった回数 0。"""
    spec = load_training_specs("cea08_field_inputs")["overhead"]
    c = Condition(name="t", scale="t", field=Field(W=60.0, H=40.0), N=8, R=1, training=spec)
    phys = W.phys_fix(1, (1.50, 1.0))
    w = start(phys, "overhead", 1, cond=c)
    p = w.pickers[1]
    W.walker(w, 1, 0.5, [0.2], 0.49, 0.0, phase=P.MOVING)
    p.pos = (0.5, 1.0)
    assert traffic.blocked(w, 1, phys, 0.5) is False
    assert W.at(p.pos, 0.5, 1.0)
    W.place(w, 1, (0.5, 0.3), phase=P.WAITING)
    assert W.at(traffic.drop_pos(w, 1), 0.5, 0.3)
    st = W.stats(w)
    assert (st.n_person_blocks, st.n_drop_shift, st.n_drop_nowhere) == (0, 0, 0)


# ===== 足し（2026-12-23。4e・fc の頼み: 土台の仕組み 8 だけを見る場面。書いただけで、回していない） =====
def test_trunk_8_depot_unloads_one_vehicle_at_a_time() -> None:
    """(d1) だけ: 同時に降ろせるのは 1 台。降ろし始めてから降ろし終えるまで、場所をふさぐ。1 箱 10 s。
    標準 κ3・2 台。どちらも 20 kg の箱 1 つを積んで、手前の枕地を拠点 (0, 0) へ走る（0.5 m/s）。台 0 は (1.1, 0)、
    台 1 は (2.0, 0) から。台 0 が先に動き、先に着く（順を入れ替えた組・後の台が降ろし始める時刻は (d2) なので、
    ここでは見ない）。
    - 台 0 は 1.1 ÷ 0.5 = 2.2 s（5 tick 目の途中）に着いて降ろし始める: 5 tick 目の終わりに、届いた量 20 kg・
      荷役の残り 10 − (2.5 − 2.2) = 9.7 s。降ろし終えるのは 2.2 + 10 = 12.2 s（25 tick 目の途中）。
    - 台 1 は 2.0 ÷ 0.5 = 4.0 s（8 tick 目の終わり）に着く。場所は 12.2 s までふさがっているので、24 tick 目
      （12.0 s）の終わりまでは降ろし始めない: 届いた量は 20 kg のまま、箱を積んだまま拠点にいる。
    - 降ろしている台（相 IDLE・荷役の残り > 0）は、どの tick の終わりにも 1 台以下。
    - 60 tick 目（30 s）には、2 台とも降ろし終えている（12.2 s から降ろしても 22.2 s）: 届いた量 40 kg。"""
    phys = W.phys_fix(3, W.STANDARD3)
    w = M.free_world(phys, "vsp_r25", 2)
    a, b = w.robots
    a.pos, b.pos = (1.1, 0.0), (2.0, 0.0)
    for r in w.robots:
        r.phase, r.bin_count, r.carrying_kg, r.ready = R.TO_DEPOT, 1, 20.0, False
    w.full_out = 2
    for n in range(1, 61):
        traffic.begin_tick(w, 0.5)
        w.tick_end = 0.5 * n
        for rid in (0, 1):
            agents.step_robot(w, rid, phys, 0.5)
        assert sum(1 for r in w.robots if r.phase is R.IDLE and r.busy_s > 1e-9) <= 1, n
        if n < 5:
            assert w.delivered_kg == pytest.approx(0.0), n
        elif n < 25:
            assert w.delivered_kg == pytest.approx(20.0), n
        if n == 5:
            assert a.phase is R.IDLE and a.busy_s == pytest.approx(9.7)
        if 8 <= n < 25:
            assert W.at(b.pos, 0.0, 0.0) and b.bin_count == 1, n
    assert w.delivered_kg == pytest.approx(40.0)
    assert a.busy_s == pytest.approx(0.0) and b.busy_s == pytest.approx(0.0)
