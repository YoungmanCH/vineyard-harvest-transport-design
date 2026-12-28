"""(m1) の記録の、数え分けのテスト（組 D。書き手 11。2026-12-23）。期待は (m1) の文から手で数えた回数。

世界は本物（W.lane_world。60 × 40 m・畝間 2.0 m・幅 1.32 m か 0.60 m）。道は、(m1) の数え方だけを見るため、
use_record.route へ直に渡す（どの道を選ぶかは、ここでは見ない）。通路 2 の中心は x = 4.0、面は 3.2 と 4.8。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import tests._world15 as W
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide
from src.sim_rt.traffic import use_record as ur

XY = tuple[float, float]


def _counts(w: World) -> tuple[int, int, int]:
    st = W.stats(w)
    return st.n_detour, st.n_retreat, st.n_retreat_served


def _world(body: str = "w132") -> World:
    return W.lane_world(W.phys_real(body, "kg20"), "vsp_r20", r=1)


def _go(w: World, pts: list[XY], dest: XY | None = None) -> None:
    ur.route(w, w.traffic, 0, dest or pts[-1], pts)


def _inside(w: World, y: float, cx: float = 4.0, far: bool = False) -> None:
    W.enter(w, 0, (cx, y), far=far)
    ur.memo(w.traffic).routes.clear()
    ur.memo(w.traffic).heading.clear()
    w.traffic.n_detour = w.traffic.n_retreat = w.traffic.n_retreat_served = 0


def _early(w: World, goal: XY) -> None:
    r = w.robots[0]
    r.phase, r.serving, r.goal = R.TO_PICKUP, 0, goal


def test_m1_early_vehicle_at_the_far_entrance_is_a_detour() -> None:
    """「満杯前に出た台の入口選びも数える」。台は拠点 (0, 0)、見込んだ場所は (3.2, 30)。いちばん近い道の入口は
    手前（4 + 30 = 34 m。奥からは 40 + 4 + 10 = 54 m）。手前で待つ道 0 回、奥で待つ道 1 回。同じ道を続けても、
    手前へ戻してまた奥を選んでも、増えない（入口ごとに 1 回）。"""
    w = _world()
    W.place(w, 0, (3.2, 30.0))
    _early(w, (3.2, 30.0))
    near, far = [(0.0, 0.0), (4.0, 0.0)], [(0.0, 0.0), (0.0, 40.0), (4.0, 40.0)]
    _go(w, near)
    assert _counts(w) == (0, 0, 0)
    for pts in (far, far, near, far):
        _go(w, pts)
        assert _counts(w) == (1, 0, 0)


@pytest.mark.parametrize("other,key,want", [
    (None, ("go_round", 40.0, 0.0, 0), (0, 0, 0)), (24.0, ("go_round", 40.0, 0.0, 0), (0, 0, 0)),
    (None, ("ask_partner", 0.0, 0.0, 0), (0, 0, 0)), (None, ("ask_partner", 0.0, 40.0, 0), (0, 0, 0))])
def test_m1_early_vehicle_that_goes_out_to_wait_is_not_a_detour(other: float | None, key: tuple[str, float, float, int],
        want: tuple[int, int, int]) -> None:
    """相手 (3.2, 15) の先の側 (4, 30) にいて、見込んだ場所 (3.2, 18) へ進んでいた台が、奥の枕地へ出て手前から
    入り直すと決めた（③）か、相手に空けてもらって手前の枕地へ出ると決めた（②）。「枕地へ出て満杯を待つ動きは
    数えない」ので、遠回りも引き返しも 0 回（出た後に、選んであった入口へ向かう間も 0 回）。③ で、相手でない人が
    y = 24 にいて通れず、向きを変えて出る時も、満杯を待つために出るので 0 回。"""
    out, back = key[1], key[2]
    w = _world()
    _inside(w, 30.0)
    W.place(w, 0, (3.2, 15.0))
    if other is not None:
        W.place(w, 1, (4.8, other))
    _early(w, (3.2, 18.0))
    _go(w, [(4.0, 30.0), (4.0, 29.0)])
    assert _counts(w) == (0, 0, 0)
    decide.commit(w.traffic, 0, "spot", key)
    for _ in range(2):
        _go(w, [(4.0, 30.0), (4.0, out)])
        assert _counts(w) == want
    w.robots[0].pos, w.traffic.at[0] = (4.0, out), None
    decide.forget(w.traffic, 0, "spot")
    _go(w, [(4.0, out), (4.0, back)] if out == back else [(4.0, out), (2.0, out), (2.0, back), (4.0, back)])
    assert _counts(w) == want


def test_m1_going_out_as_decided_is_not_counted_after_the_partner_changes_aisles() -> None:
    """(h10)「出ると決めたら、枕地へ出るまで選び直さない」台は、同じ相手が別の通路へ移っても、決めた枕地へ出る。(m1) その動きは、
    遠回りにも引き返しにも数えない。台 (4, 5) は奥の枕地 40 へ出ると決めてある。相手は通路 4 の (7.2, 5) へ移った（近い入口は
    手前）。出る間は 0 回。出た後は、奥の枕地からは奥の入口が近い（35 m と、手前へ渡る 40 + 5 m）ので、奥で待つのも 0 回。"""
    w = _world()
    _inside(w, 5.0)
    W.place(w, 0, (7.2, 5.0))
    _early(w, (7.2, 5.0))
    decide.commit(w.traffic, 0, "spot", ("held", 40.0, "none", 0))
    for y in (5.0, 20.0):
        w.robots[0].pos = (4.0, y)
        _go(w, [(4.0, y), (4.0, 40.0)])
        assert _counts(w) == (0, 0, 0)
    w.robots[0].pos, w.traffic.at[0] = (4.0, 40.0), None
    decide.forget(w.traffic, 0, "spot")
    _go(w, [(4.0, 40.0), (8.0, 40.0)])
    assert _counts(w) == (0, 0, 0)


def test_m1_after_backing_out_of_crates_the_next_way_is_not_a_detour() -> None:
    """「後退で枕地へ出た後に、同じ行き先のまま選ぶ道も、遠回りには数えない」。(4, 10) から奥の枕地へ進む台の先
    （y = 20）に、箱だけで通れない組（両側の面の箱）。来た側へ出る: 引き返し 1 回。枕地へ出た後に、通る通路を
    3（x = 6）から 1（x = 2）に替えても、遠回り 0 回。"""
    w = _world()
    _inside(w, 10.0)
    w.robots[0].phase, w.robots[0].serving = R.TO_DEPOT, None
    w.ground += [W.crate(1, (3.2, 20.0)), W.crate(2, (4.8, 20.0))]
    end = (4.0, 40.0)
    _go(w, [(4.0, 10.0), end])
    _go(w, [(4.0, 10.0), (4.0, 0.0), (6.0, 0.0), (6.0, 40.0), end])
    assert _counts(w) == (0, 1, 0)
    w.robots[0].pos, w.traffic.at[0] = (4.0, 0.0), None
    _go(w, [(4.0, 0.0), (2.0, 0.0), (2.0, 40.0), end])
    assert _counts(w) == (0, 1, 0)


@pytest.mark.parametrize("left,want", [(False, (0, 1, 0)), (True, (0, 0, 1))])
def test_m1_loaded_place_counts_only_while_a_crate_is_left(left: bool,
        want: tuple[int, int, int]) -> None:
    """「土台の道を止めている組に、用を済ませた相手（…積んだ所に残る箱）がいれば」。台 (4, 10) は y = 11 で箱を
    積み終えた。先の右の面 (4.8, 12) の人のために通れず、来た側へ出る。積んだ所に箱が残っていなければ
    「途中でふさがれて」、残っていれば（人と 1.0 m = 同じ組）「用を済ませた後」。"""
    w = _world()
    _inside(w, 10.0)
    w.robots[0].phase, w.robots[0].serving = R.TO_DEPOT, None
    W.place(w, 1, (4.8, 12.0))
    if left:
        w.ground.append(W.crate(1, (3.2, 11.0)))
    w.traffic.loaded[0] = (2, 11.0)
    end = (4.0, 40.0)
    _go(w, [(4.0, 10.0), end])
    _go(w, [(4.0, 10.0), (4.0, 0.0), (6.0, 0.0), (6.0, 40.0), end])
    assert _counts(w) == want


def test_m1_served_person_outside_the_blocking_group_is_not_the_cause() -> None:
    """同じ句。幅 0.60 m は、人 1 人の横は通れて、向かい合う 2 人の間だけ通れない。受け渡した人 0 は (3.2, 10.5)
    に 1 人でいて、道を止めているのは y = 20 の向かい合う 2 人（人 1・2）: 「途中でふさがれて引き返した」。"""
    w = _world("w060")
    _inside(w, 10.0)
    w.robots[0].phase, w.robots[0].serving = R.TO_DEPOT, None
    W.place(w, 0, (3.2, 10.5), phase=P.PICKING)
    W.place(w, 1, (3.2, 20.0))
    W.place(w, 2, (4.8, 20.0))
    w.traffic.served[0] = {0}
    end = (4.0, 40.0)
    _go(w, [(4.0, 10.0), end])
    _go(w, [(4.0, 10.0), (4.0, 0.0), (6.0, 0.0), (6.0, 40.0), end])
    assert _counts(w) == (0, 1, 0)


@pytest.mark.parametrize("body,training,faces,cx", [
    ("w060", "vsp_r20", (3.2, 4.8), 4.0), ("w038", "vsp_r20", (3.2, 4.8), 4.0),
    ("w132", "vsp_r25", (3.95, 6.05), 5.0)])
def test_m1_turning_back_after_a_hand_over_is_the_served_column(
        body: str, training: str, faces: XY, cx: float) -> None:
    """「土台の道を止めている組に、用を済ませた相手（受け渡した人…）がいれば「用を済ませた後、来た側へ出た」」。
    奥から来た台が、(左の面, 30) の人 0 と受け渡す。向かいの (右の面, 30) に、摘み続ける人 1。拠点への土台の道は
    2 人の間（どの幅も通れない）。受け渡しの後に来た側（奥）へ出る: (遠回り, 途中, 用の後) = (0, 0, 1)。幅の狭い
    台は、相手から横の範囲より離れた所で受け渡すので、tr.served は、次の tick に消える。"""
    phys = W.phys_real(body, "kg20")
    w = W.lane_world(phys, training, r=1)
    tr, r = w.traffic, w.robots[0]
    _inside(w, 32.5, cx, far=True)
    W.place(w, 0, (faces[0], 30.0), phase=P.WAITING)
    w.pickers[0].crate_kg = 20.0
    W.place(w, 1, (faces[1], 30.0))
    for n in range(40):
        traffic.begin_tick(w, 0.5)
        for pid in (0, 1):
            agents.step_picker(w, pid, phys, n * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        if r.n_served and r.busy_s <= 1e-9:
            break
    assert r.n_served == 1
    r.phase = R.TO_DEPOT                                     # 荷役が終わった tick の残りで、もう出始めた台もいる
    x2 = cx + tr.rules.pitch
    _go(w, [r.pos, (cx, 40.0), (x2, 40.0), (x2, 0.0), (0.0, 0.0)])
    assert _counts(w) == (0, 0, 1)


def test_m1_a_tick_that_ends_blocked_is_not_a_tick_walked() -> None:
    """「歩けた tick が 2 以下で、また止められた時は、同じ 1 回」。歩いて着いた残りの 0.1 s で止められる → 2 tick
    歩く → 止められる: 歩けた tick は 2 → 1 回。もう 3 tick 歩いて止められる → 2 回。"""
    w = _world("w060")
    tr, p = w.traffic, w.pickers[1]
    p.phase, p.pos = P.MOVING, (3.2, 10.0)

    def walk(n: int) -> None:
        for _ in range(n):
            traffic.begin_tick(w, 0.5)
            p.pos = (3.2, p.pos[1] + 0.395)

    def blocked() -> None:
        ur.person_lost(w, tr, 1, 0.1, False)

    walk(1)
    blocked()
    walk(2)
    traffic.begin_tick(w, 0.5)
    blocked()
    assert W.stats(w).n_person_blocks == 1
    walk(3)
    traffic.begin_tick(w, 0.5)
    blocked()
    assert W.stats(w).n_person_blocks == 2


@pytest.mark.parametrize("n,want", [(0, True), (1, False)])
def test_choose_rejects_a_run_with_a_crate_in_the_way_on_the_headland(n: int, want: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """採る線の ②（V10 = 0。§6.3）: 見張り V10 が 1 件でもあれば、線 ①〜④ は通らない。"""
    path = Path(__file__).resolve().parents[1] / "harness" / "choose.py"
    monkeypatch.syspath_prepend(str(path.parent))            # choose は、同じ所の hcommon を読む
    spec = importlib.util.spec_from_file_location("choose15", path)
    assert spec is not None and spec.loader is not None
    choose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(choose)
    mon = {k: 0 for k in (*choose.ZERO, "V4_ticks", "V4w_ticks", "V5r", "V9_max", "V1_pass", "V1b_pass")}
    row = {"i": 0, "seed": 0, "why": "done", "mon": {**mon, "V10": n}, "tr": {"n_forced": 0}}
    assert choose.lines_1_to_4([row]) is want
    # 見張りが見ていない回・数の合わない回・回が 0 件は、破れが 0 でも通らない
    assert not choose.lines_1_to_4([])
    assert not choose.lines_1_to_4([{**row, "monitor_error": "x"}])
    assert not choose.lines_1_to_4([{**row, "mon": {k: v for k, v in mon.items() if k != "V10"}}])
    assert not choose.lines_1_to_4([{**row, "mon": mon, "tr": {"n_forced": 1}}])
    assert not choose.lines_1_to_4([{k: v for k, v in row.items() if k != "tr"}])
    assert not choose.lines_1_to_4([{**row, "tr": {}}])
