"""cea15 F15（15-6: 満杯の見込みに、終盤の手伝いへ移ることを入れる）の確かめ。

手伝い先の選び方（helping._remaining・candidates・plan_help。場所と時刻をずらした選び方）、見込み
（predict.forecast）、足し算との一致。計画は CEA/experiments/projects/15-sim-fixes/F15-forecast-help.md。
期待値は計画書 §6.6 の手計算。世界は、棚の下を横切れる圃場（道のり = |dx| + |dy|。12 のテストの手組みの世界と同じ形）。
歩く 1 m/s・摘む 0.125 kg/s・畑の平均の収量 1 kg/m・株 1 本 2 kg（取り分の下限 2 kg）。
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.domain import geometry
from src.domain.helping import Candidate
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.units import HarvestUnit
from src.sim_rt import engine, helping, predict
from src.sim_rt.clock import Clock
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R, PickerRT, RobotRT, UnitBoard, World

LP = geometry.LanePitch(4.0, "open")
ROW = tuple(Bunch(2.0, float(y), 1.0) for y in range(1, 21))              # 相手の畝: 1 kg の房が y = 1 … 20 に 20 個
U0 = (Bunch(6.0, 1.0, 2.0), Bunch(6.0, 5.0, 2.0), Bunch(6.0, 9.0, 2.0))   # 手伝う人の畝（y = 1 … 9）
OWN = (Bunch(6.0, 1.0, 2.0),)                                             # 手伝う人の畝が 1 房だけの世界（足し算）


def _phys(on: bool = True, box: float = 10.0):
    """ロボットは 0.5 m/s・交換 0 s・積載 5 箱。公称の摘む速さは 0.125 kg/s（箱の大きさに合わせる）。"""
    return SimpleNamespace(
        robot=SimpleNamespace(speed=0.5, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=0.0, overrides={}, bin_capacity=5),
        picker=SimpleNamespace(harvest_rate=450.0 / box, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=10.0, drop_time=10.0,
                               help=SimpleNamespace(enabled=on, min_share_kg=0.5, min_share_vines=1.0,
                                                    min_pick_to_walk=1.0)),
        crate=SimpleNamespace(capacity=box),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0, gate_estimate="rollout", full_order="fifo",
                                 early="path"),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))


def _unit(key: int, bunches: tuple[Bunch, ...]) -> HarvestUnit:
    return HarvestUnit((key, 0), bunches, (bunches[0].x, bunches[0].y), (bunches[-1].x, bunches[-1].y))


def _world(*pickers: PickerRT, own: tuple[Bunch, ...] = U0, box: float = 10.0, walk_s_per_kg: float = 0.0) -> World:
    """作業者 0 が手伝う人、1 が相手。単位は 2 つとも取られている（空いた単位は無い）。ロボットは拠点に 1 台。"""
    return World(field=Field(8.0, 40.0), box_kg=box, pickers=pickers, robots=(RobotRT(pos=(0.0, 0.0)),),
                 lane_pitch=LP, board=UnitBoard(units=(_unit(0, own), _unit(1, ROW)), taken=[True, True]),
                 walk_s_per_kg=walk_s_per_kg, vine_kg=2.0, yield_per_m=1.0)


def _picking(seq: tuple[Bunch, ...], i: int = 0, left: float | None = None, **kw) -> PickerRT:
    """列の i 番目の房の所で、その房を摘み始める人。left を渡すと、その房を残り left kg まで摘んだ所。"""
    return PickerRT(pos=(seq[i].x, seq[i].y), seq=seq, i=i, pick_left=seq[i].mass if left is None else left,
                    phase=P.PICKING, rate_kg_s=0.125, **kw)


def _pair(i: int, *more: PickerRT) -> World:
    """1 つの畝を、両端から摘む 2 人。作業者 0 は y = 20 → 14 の 7 房の初め、作業者 1 は y = 1 … 13 の i 番目の房。"""
    w = _world(_picking(tuple(reversed(ROW[13:]))), _picking(ROW[:13], i, crate_kg=1.0), *more)
    w.help_partner.update({0: 1, 1: 0})
    return w


def _fc(f: predict.Forecast) -> tuple[float, float, float, bool]:
    return (f.dt, f.place[0], f.place[1], f.last)


# ===== 手伝い先の選び方: 場所と時刻をずらす（計画 §6.6.1） =====
@pytest.mark.parametrize("after_s,expect", [
    (0.0, (0, (1.0,) * 20)), (32.0, (4, (1.0,) * 16)), (36.0, (4, (0.5,) + (1.0,) * 15)), (200.0, (20, ()))])
def test_remaining_after_some_seconds(after_s, expect):
    w = _world(_picking(U0, 1), _picking(ROW))
    assert helping._remaining(w, w.pickers[1], _phys(), after_s) == expect


@pytest.mark.parametrize("pos,after_s,row,expect", [
    (None, 0.0, ROW, (1, 12)),                       # 今いる場所 (6, 5) から、今の残りで
    ((6.0, 9.0), 0.0, ROW, (1, 11)),                 # 畝の終わり (6, 9) から
    ((6.0, 9.0), 32.0, ROW, (1, 13)),                # 32 s 後（相手は 4 房進んでいる）
    ((6.0, 9.0), 0.0, ROW[:5], (1, 3)),              # 相手の残りが 5 房
    ((6.0, 9.0), 32.0, ROW[:5], None)])              # 32 s 後には 1 房しか残らない: 手伝わない
def test_plan_help_from_a_place_and_a_time(pos, after_s, row, expect):
    w = _world(_picking(U0, 1), _picking(row))
    assert helping.plan_help(w, 0, _phys(), pos, after_s) == expect


def test_try_help_splits_where_plan_help_says():
    done = PickerRT(pos=(6.0, 9.0), seq=U0, i=3, crate_kg=5.0, phase=P.PICKING, rate_kg_s=0.125)   # 畝を摘み終えた所
    w, phys = _world(done, _picking(ROW)), _phys()
    assert helping.plan_help(w, 0, phys) == (1, 11)
    assert helping.try_help(w, 0, phys) is True
    h, k = w.pickers
    assert k.seq == ROW[:11] and h.seq == tuple(reversed(ROW[11:]))
    assert (h.i, h.phase, w.help_log[0].n, w.help_log[0].walk_m) == (0, P.MOVING, 9, 15.0)


def _c(pid: int, n: int, walk: float, meet: float) -> Candidate:
    return Candidate(pid=pid, masses=(1.0,) * n, rate_kg_s=0.125, walk_s=walk, meet_s=meet)


_THIRD = Candidate(pid=2, masses=(2.0, 2.0), rate_kg_s=0.125, walk_s=8.0, meet_s=math.inf)   # 3 人目（(6, 5) で摘む。残り 2 房）


@pytest.mark.parametrize("pid,after_s,expect", [
    (2, 0.0, [_c(0, 7, 1.0, 16.0), _c(1, 2, 0.0, 56.0)]),     # 3 人目から見る: 2 人とも候補。反対側の人が着くまで 16 s・56 s
    (2, 8.0, [_c(0, 6, 1.0, 8.0)]),                           # 8 s 後: 作業者 1 は 1 房しか残らない。着くまで 16 − 8
    (2, 24.0, [_c(0, 4, 1.0, math.inf)]),                     # 24 s 後: 反対側の人は、もう摘み終えている
    (1, 0.0, [_c(0, 7, 1.0, math.inf), _THIRD]),              # 反対側から来るのが自分: 来ないと見る
    (1, 8.0, [_c(0, 6, 1.0, math.inf), Candidate(pid=2, masses=(1.0, 2.0), rate_kg_s=0.125, walk_s=8.0, meet_s=math.inf)])])
def test_candidates_at_a_later_time(pid, after_s, expect):
    w = _pair(11, _picking(U0, 1))                   # 作業者 1 の残りは 2 房（16 s）。作業者 0 の残りは 7 房（56 s）
    assert helping.candidates(w, pid, _phys(), (2.0, 13.0), after_s) == expect


# ===== 見込み（計画 §6.6.2） =====
# cea15 F9（15-4）: 今の単位でまだ摘める量 = 今の房の残り ＋ 残りの長さ × 平均の収量 × (B − U) ÷ B。台帳は、手伝う人の畝
# U0（房 3 個）と相手の畝 ROW（房 20 個）の 2 単位なので、(B − U) ÷ B = (23 − 2) ÷ 23 = 21/23。手伝い先の範囲は、
# 今までどおり、入口から数えて 長さ × 平均の収量（1 kg/m）。手伝い先を選ぶ時刻は、今の単位を摘み終える見込みの時刻。
K = 21.0 / 23.0
OWN_KG = 4.0 * K + 1.0              # (6, 5) で房を残り 1 kg まで摘んだ人が、自分の畝でまだ摘める量: 4 m × 21/23 + 1 = 107/23 = 4.652 kg
OWN_S = OWN_KG / 0.125              # それを摘む秒: 856/23 = 37.217 s
REST = 5.0 - OWN_KG                 # 箱の空き 5 kg のうち、自分の畝で埋まらない分: 8/23 = 0.348 kg


@pytest.mark.parametrize("on,last_out,row,box,expect", [
    (False, False, ROW, 10.0, (OWN_S, 6.0, 9.0, True)),      # 手伝いなし: 従来どおり、畝の終わりで尽きる（37.217 s）
    (True, True, ROW, 10.0, (OWN_S, 6.0, 9.0, True)),        # 最後の箱を出した人: 同じ
    (True, False, ROW[:5], 10.0, (OWN_S, 6.0, 9.0, True)),   # 手伝う相手がいない（37.2 s 後、相手の残りは 1 房）: 同じ
    (True, False, ROW, 10.0, (55.0, 2.0, 20.0 - REST, False)),             # 手伝い先で満杯になる（場所は (2, 19.652)）
    (True, False, ROW, 20.0, (OWN_S + 15.0 + 40.0, 2.0, 15.0, True))])     # 手伝い先を摘み終えても満杯にならない: 92.217 s
def test_forecast_follows_the_picker_to_the_one_they_will_help(on, last_out, row, box, expect):
    """作業者 0 は (6, 5) で、2 kg の房を残り 1 kg まで摘んだ所。箱の中身 5 kg。自分の畝でまだ摘める量は 4.652 kg
    （37.217 s）で、箱の空き 5 kg（箱 20 kg なら 15 kg）に足りないので、畝の終わり (6, 9) で摘む物が尽きる。
    手伝い先（37.217 s 後に選ぶ）: 相手は 4.652 kg 進み、残りは 0.348 kg の房 1 個と 1 kg の房 15 個（15.348 kg）。
    取り分の目安 (15.348 − 0.125 × 15) ÷ 2 = 6.736 kg → 末尾から 6 房（y = 20 … 15）。分け目は列の 14 番目 (2, 15)。
    (6, 9) から末尾 (2, 20) へ 15 m（15 s）歩き、(2, 20) → (2, 15) の 5 m（5 kg）を摘む。
    箱 10 kg: 残り 0.348 kg ÷ 0.125 = 2.783 s。合計 37.217 + 15 + 2.783 = 55.0 s（= 5 kg ÷ 0.125 + 15 s）。場所は、
    末尾から 0.348 m の (2, 19.652)。箱 20 kg: 残り 10.348 kg > 5 kg なので、5 kg（40 s）を摘んで (2, 15) で尽きる。"""
    w = _world(_picking(U0, 1, left=1.0, crate_kg=5.0, last_box_out=last_out), _picking(row), box=box)
    assert _fc(predict.forecast(w, _phys(on, box), 0, 0.125)) == pytest.approx(expect, abs=1e-9)


def test_forecast_does_not_send_one_onto_the_other_end_of_the_same_row():
    """両端から摘む 2 人は、同じ頃に摘み終える。今の残りのまま選ぶと、相手の残りへ移ると見てしまう。
    作業者 1 は (2, 7) で、自分の範囲の終わり (2, 13) まで 6 m。まだ摘める量は 今の房 1 kg + 6 m × 21/23 = 149/23 =
    6.478 kg（51.826 s）。その時、作業者 0（7 房・7 kg）の残りは 0.522 kg の 1 房だけなので、手伝わない。"""
    w, phys = _pair(6), _phys()
    assert helping.plan_help(w, 1, phys, (2.0, 13.0)) == (0, 4)          # 時刻をずらさない選び方（見込みは使わない）
    own_s = (6.0 * K + 1.0) / 0.125                                       # 1192/23 = 51.826 s
    assert _fc(predict.forecast(w, phys, 1, 0.125)) == pytest.approx((own_s, 2.0, 13.0, True), abs=1e-9)


# ===== 動かして確かめる: 足し算との一致（計画 §6.6.3） =====
def test_robot_leaves_for_the_helpers_next_crate_at_the_summed_time():
    """History-gate・1 台。作業者 0 は 16.0 s に自分の房を摘み終え、相手の末尾へ 23 m 歩いて、65.0 s に満杯になる。

    ロボットは、作業者 0 が自分の房を摘んでいる間は出ない（見込みが、手伝いへ移ることを知っている）。27.5 s に拠点を
    出て、65.0 s に満杯で待ち始めた作業者 0 の所へ 67.5 s に着く。
    """
    h = _picking(OWN, crate_kg=95.0, fills=[800.0])                      # 箱は 100 kg。あと 5 kg で満杯
    k = _picking(ROW, fills=[800.0])
    w, phys = _world(h, k, own=OWN, box=100.0, walk_s_per_kg=1.0), _phys(True, 100.0)
    r, c, pol = w.robots[0], Clock(dt=0.5), get_policy("predictive_adaptive_reject")

    def run_to(t: float) -> None:
        while c.t < t - 1e-9:
            engine.step(w, phys, pol, c.t, c.dt)
            c.tick()

    run_to(27.5)
    assert (r.phase, r.serving, r.pos) == (R.IDLE, None, (0.0, 0.0))
    assert [(e.helper, e.target, e.n) for e in w.help_log] == [(0, 1, 7)]
    run_to(28.0)
    assert (r.phase, r.serving) == (R.TO_PICKUP, 0)
    assert r.goal == pytest.approx((2.0, 17.0), abs=1e-9)
    run_to(70.0)
    assert h.waits == pytest.approx([2.5], abs=1e-9)
    assert r.n_served == 1 and r.travel_empty_m == pytest.approx(20.0, abs=1e-9)


# ===== 見直しの指摘で足した分（計画 §6.6.4）: pos なしの候補・(h5b) が見込みを変える場面・手伝い先が 1 房・移った後も箱が空 =====
ROW2 = tuple(Bunch(2.0, float(y), 2.0) for y in (2, 4, 6, 8, 10))        # 2 kg の房が 2 m おきに 5 個（手伝い先が 1 房になる世界）


# (1) pos なし（実際の手伝いの選び方）では、組の相手が自分でも、着くまでの時間を消さない
@pytest.mark.parametrize("pos,meet", [(None, 16.0), ((2.0, 12.0), math.inf)])
def test_candidates_keep_the_meeting_time_unless_called_for_a_forecast(pos, meet):
    w = _pair(11)                                    # 作業者 1 は (2, 12) で摘んでいる。残り 2 房（16 s）
    assert helping.candidates(w, 1, _phys(), pos) == [_c(0, 7, 2.0, meet)]


# (2) (h5b) の直しが、見込みの値を変える場面: 組の相手の残りが長く、自分が先に摘み終える
BACK_KG = 2.0 * K + 1.0             # (2, 3) にいる作業者 1 が、(2, 5) までにまだ摘める量: 今の房 1 kg + 2 m × 21/23 = 65/23 = 2.826 kg
BACK_S = BACK_KG / 0.125            # それを摘む秒: 520/23 = 22.609 s


@pytest.mark.parametrize("crate,expect", [
    (1.0, (BACK_S + 1.0 + 40.0, 2.0, 11.0, True)),               # 手伝い先を摘み終えても満杯にならない: 63.609 s
    (5.0, (41.0, 2.0, 6.0 + (5.0 - BACK_KG), False))])           # 手伝い先で満杯になる: (2, 8.174)
def test_forecast_sends_one_back_to_the_partner_who_still_has_a_long_way(crate, expect):
    """作業者 0 は y = 20 → 6 の 15 房、作業者 1 は y = 1 … 5 の 3 番目（残り 3 房）。見込みは、作業者 1 が 22.609 s 後に
    (2, 5) で摘み終えると見る。直す前は、反対側から来る人（＝自分）が 24 − 22.609 = 1.391 s 後に着くと見て、手伝わなかった。
    手伝い先（22.609 s 後に選ぶ）: 作業者 0 は 2.826 kg 進み、残りは 0.174 kg の房 1 個と 1 kg の房 12 個（12.174 kg）。
    (2, 5) から末尾 (2, 6) へ 1 m（1 s）。取り分の目安 (12.174 − 0.125 × 1) ÷ 2 = 6.024 kg → 末尾から 6 房（y = 6 … 11）。
    分け目は列の 9 番目 (2, 11)。(2, 6) → (2, 11) の 5 m（5 kg）を摘む。
    箱の中身 1 kg: 空き 9 − 2.826 = 6.174 kg > 5 kg。5 kg（40 s）を摘んで (2, 11) で尽きる。22.609 + 1 + 40 = 63.609 s。
    箱の中身 5 kg: 空き 5 − 2.826 = 2.174 kg（17.391 s）。22.609 + 1 + 17.391 = 41.0 s（= 5 ÷ 0.125 + 1）。(2, 6 + 2.174)。"""
    w = _world(_picking(tuple(reversed(ROW[5:]))), _picking(ROW[:5], 2, crate_kg=crate))
    w.help_partner.update({0: 1, 1: 0})
    phys = _phys()
    assert helping.plan_help(w, 1, phys, (2.0, 5.0), BACK_S) == (0, 9)
    got = _fc(predict.forecast(w, phys, 1, 0.125))
    assert got == pytest.approx(expect, abs=1e-9)
    assert got != pytest.approx((BACK_S, 2.0, 5.0, True), abs=1e-9)      # 直す前の値（手伝わずに、(2, 5) で尽きる）


# (3) 手伝い先の範囲が 1 房（歩いて行く端と、摘み終える端が同じ場所）
def test_forecast_when_the_range_to_help_is_a_single_bunch():
    """見込みは、手伝い先の量を 長さ × 平均の収量 で見るので、1 房だけの範囲（長さ 0）は 0 kg と見る。着いた時に尽きると返す。
    作業者 0 は (6, 5) で房を残り 1 kg まで摘んだ所（箱の中身 5 kg）。自分の畝は 4.652 kg（37.217 s）で尽きる。その時、
    相手（2 kg の房 5 個）は 4.652 kg 進み、残りは 1.348 kg の房 1 個と 2 kg の房 2 個（5.348 kg）。(6, 9) から末尾
    (2, 10) へ 5 m。取り分の目安 (5.348 − 0.125 × 5) ÷ 2 = 2.361 kg → 末尾の 1 房だけ（分け目は列の 4 番目）。
    着くのは 37.217 + 5 = 42.217 s。"""
    w, phys = _world(_picking(U0, 1, left=1.0, crate_kg=5.0), _picking(ROW2)), _phys()
    assert helping.plan_help(w, 0, phys, (6.0, 9.0), OWN_S) == (1, 4)    # 取るのは、末尾の 1 房だけ
    assert _fc(predict.forecast(w, phys, 0, 0.125)) == pytest.approx((OWN_S + 5.0, 2.0, 10.0, True), abs=1e-9)


@pytest.mark.parametrize("on,left,expect", [
    (True, 0.0, (5.0, 2.0, 10.0, True)),             # 房も摘み終えた・手伝い先（1 房）へ移る: 着く 5 s 後に、手伝い先で要る（cea15 F16 (c3)）
    (True, 2.0, (16.0, 6.0, 9.0, True)),             # 房の残り 2 kg（16 s）: その間に相手は 1 房進み、残り 2 房。取り分の目安 (4 − 0.625) ÷ 2 = 1.69 kg は 1 房（2 kg）に届かず、手伝わない
    (False, 2.0, (16.0, 6.0, 9.0, True)),            # 手伝いなし・房の残りあり: 房の残り 2 kg を摘み終える 16 s 後に、自分の畝の終わりで要る（cea15 F16 (c1)・F9）
    (False, 0.0, (math.inf, 6.0, 9.0, True))])       # 手伝いなし・房も摘み終えた: 箱が空のまま終わる
def test_forecast_with_an_empty_crate_at_the_last_bunch(on, left, expect):
    w = _world(_picking(U0, 2), _picking(ROW2[2:]))  # 作業者 0 は畝の最後の房 (6, 9)・箱は空。相手は 2 kg の房 3 個
    w.pickers[0].pick_left = left
    f = predict.forecast(w, _phys(on), 0, 0.125)
    assert (f.dt, f.place, f.last) == (expect[0], expect[1:3], expect[3])
