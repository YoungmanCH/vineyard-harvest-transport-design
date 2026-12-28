"""cea21: 通れない所がある時の道（計画 projects/21-slope-impassable/plan.md §6.5 の手計算）。"""
import importlib.util
import pickle
import random
import sys
from pathlib import Path

import pytest

from src.domain import geometry as g
from src.sim_rt import kinematics as kin

H = 100.0
SIDE = 1e-6


def vsp(blocks=(), vblocks=()):
    return g.LanePitch(2.5, "aisle", 0.2, blocks=blocks, vblocks=vblocks, last=40)


def test_people_go_round_through_the_nearest_free_alley():
    lp = vsp(blocks=((4, 60.0),))
    path = g.field_path((8.95, 20.0), (11.05, 80.0), H, lp)
    want = ((8.95, 20.0), (8.95, 0.0), (8.55, 0.0), (8.55, 100.0), (11.05, 100.0), (11.05, 80.0))
    assert len(path) == len(want) and all(q == pytest.approx(v) for q, v in zip(path, want))   # 8.55 = 畝間 3 の右の面
    assert g.field_distance((8.95, 20.0), (11.05, 80.0), H, lp) == pytest.approx(142.9)


def test_a_path_that_does_not_cross_is_unchanged():
    lp = vsp(blocks=((4, 60.0),))
    assert g.field_path((8.95, 20.0), (11.05, 50.0), H, lp) == ((8.95, 20.0), (8.95, 50.0), (11.05, 50.0))
    assert g.field_distance((8.95, 20.0), (11.05, 50.0), H, lp) == pytest.approx(32.1)


def test_people_use_the_other_headland_when_the_near_one_is_cut():
    lp = vsp(blocks=((4, 60.0),))
    path = g.field_path((8.95, 70.0), (13.55, 10.0), H, lp)
    assert path == ((8.95, 70.0), (8.95, 100.0), (13.55, 100.0), (13.55, 10.0))
    assert g.field_distance((8.95, 70.0), (13.55, 10.0), H, lp) == pytest.approx(124.6)


def test_handover_is_the_nearest_outer_side_of_the_enclosing_points():
    v = g.vehicle_lanes(vsp(vblocks=((4, 30.0), (4, 60.0), (4, 80.0))))
    assert g.handover((8.95, 40.0), H, v) == (8.95, 30.0 - SIDE)
    assert g.handover((8.95, 55.0), H, v) == (8.95, 30.0 - SIDE)        # 同じ距離は y の小さい方
    assert g.handover((8.95, 56.0), H, v) == (8.95, 80.0 + SIDE)
    assert g.handovers((8.95, 40.0), H, v) == ((8.95, 30.0 - SIDE), (8.95, 80.0 + SIDE))   # 近い順に 2 つ
    assert g.handovers((8.95, 56.0), H, v) == ((8.95, 80.0 + SIDE), (8.95, 30.0 - SIDE))
    assert g.handovers((8.95, 20.0), H, v) == ((8.95, 20.0),)
    for y in (20.0, 30.0, 90.0):                                         # 点とちょうど同じ y は、点の下の側
        assert g.reachable((8.95, y), H, v)
    assert g.handover((8.95, 80.0), H, v) == (8.95, 80.0 + SIDE)         # いちばん上の点と同じ y は、挟まれた区間の中
    assert not g.reachable((8.95, 70.0), H, v)                          # 60 と 80 の間も、どの枕地からも入れない
    assert g.reachable((8.95, 40.0), H, vsp(vblocks=((4, 30.0), (4, 60.0))))   # 人は越えられる


def test_vehicle_stops_at_the_handover_point():
    v = g.vehicle_lanes(vsp(vblocks=((4, 30.0), (4, 60.0), (4, 80.0))))
    end = (8.95, 30.0 - SIDE)
    assert g.field_path((0.0, 0.0), (8.95, 40.0), H, v) == ((0.0, 0.0), (10.0, 0.0), (10.0, end[1]), end)
    assert g.field_distance((0.0, 0.0), (8.95, 40.0), H, v) == pytest.approx(51.05)
    assert kin.advance((0.0, 0.0), (8.95, 40.0), H, 1000.0, v) == (end, False)
    assert kin.advance((0.0, 0.0), end, H, 1000.0, v) == (end, True)
    with pytest.raises(ValueError):
        g.field_path((8.95, 40.0), (0.0, 0.0), H, v)
    assert g.field_distance((8.95, 40.0), (0.0, 0.0), H, v) == pytest.approx(51.05)        # 逆向きも同じ長さ
    assert g.field_distance((8.95, 40.0), (8.95, 45.0), H, v) == pytest.approx(25.000002)  # 区間の中どうしは、渡す場所を通る


def test_vehicle_comes_round_from_the_far_headland():
    v = g.vehicle_lanes(vsp(vblocks=((4, 30.0), (4, 60.0), (4, 80.0))))
    path = g.field_path((0.0, 0.0), (8.95, 90.0), H, v)
    assert path == ((0.0, 0.0), (0.0, 100.0), (10.0, 100.0), (10.0, 90.0), (8.95, 90.0))
    assert g.field_distance((0.0, 0.0), (8.95, 90.0), H, v) == pytest.approx(121.05)


def test_open_trellis_sidesteps():
    lp = g.LanePitch(4.0, "open", blocks=((2, 50.0),), last=24)
    assert g.field_path((10.0, 20.0), (18.0, 70.0), H, lp) == ((10.0, 20.0), (12.0, 20.0), (12.0, 70.0), (18.0, 70.0))
    assert g.field_distance((10.0, 20.0), (18.0, 70.0), H, lp) == pytest.approx(58.0)
    assert g.field_path((10.0, 20.0), (10.0, 70.0), H, lp) == ((10.0, 20.0), (8.0, 20.0), (8.0, 70.0), (10.0, 70.0))
    assert g.field_distance((10.0, 20.0), (10.0, 70.0), H, lp) == pytest.approx(54.0)
    assert g.field_path((12.0, 20.0), (12.0, 70.0), H, lp) == ((12.0, 20.0), (12.0, 70.0))   # 帯の境の線の上は越えない
    two = g.LanePitch(4.0, "open", blocks=((0, 50.0), (1, 50.0)), last=1)                    # 全部の畝に点があってもよい
    assert g.field_distance((2.0, 20.0), (6.0, 70.0), H, two) == pytest.approx(54.0)


def test_vehicle_value_and_pickle():
    both = vsp(blocks=((4, 60.0),))
    assert g.vehicle_lanes(both).blocks == ((4, 60.0),) and g.vehicle_lanes(both).center
    robot = g.LanePitch(4.0, "open", vblocks=((2, 50.0),), last=24)
    assert g.vehicle_lanes(robot).blocks == ((2, 50.0),) and g.vehicle_lanes(robot) is not robot
    assert g.vehicle_lanes(g.vehicle_lanes(robot)) is g.vehicle_lanes(robot)
    plain = g.LanePitch(4.0, "open")
    assert g.vehicle_lanes(plain) is plain
    back = pickle.loads(pickle.dumps(both))
    assert (float(back), back.kind, back.wall, back.blocks, back.vblocks, back.last) == (2.5, "aisle", 0.2, ((4, 60.0),), (), 40)
    assert g.LanePitch(2.5, "aisle", 0.2, False, ()).blocks == ()            # 古い記録（5 つ組）


def test_bad_settings_are_refused():
    g.LanePitch(2.5, "row", blocks=((1, 5.0),), last=3)                      # cea15 F24: 横切れない棚・中間通路と一緒に使える
    g.LanePitch(2.5, "aisle", blocks=((1, 5.0),), aisles=(50.0,), last=3)
    for kw in (dict(kind="row", blocks=((0, 5.0), (1, 5.0)), last=1),
               dict(kind="aisle", blocks=((1, 5.0),), vblocks=((2, 5.0),), last=3),
               dict(kind="aisle", blocks=((1, 5.0), (1, 9.0)), last=3),
               dict(kind="aisle", blocks=((4, 5.0),), last=3),
               dict(kind="aisle", wall=0.2, blocks=((0, 5.0), (1, 5.0)), last=1)):
        with pytest.raises(ValueError):
            g.LanePitch(2.5, **kw)


def _base():
    """土台の geometry.py（変える前）を別の名前で読む。場所は環境変数 CEA21_BASE。

    変数が無ければ、土台との比べ（test_without_blocks_everything_equals_the_base）だけを飛ばす。ほかのテストは
    土台を読まずに、新しいコードの点の無い道と比べる（点の無い道が土台と同じことは、その比べが受け持つ）。
    """
    import os
    if "CEA21_BASE" not in os.environ:
        pytest.skip("CEA21_BASE（変える前の土台の写し）が無いので、土台との比べを飛ばす")
    path = Path(os.environ["CEA21_BASE"]) / "src/domain/geometry.py"
    spec = importlib.util.spec_from_file_location("src.domain.geometry_base", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _points(rng, lp, n, at=()):
    """sim に出てくる種類の点: 通路の中（垣根は面の x、棚は畝の中心）と、枕地の上（どの x でも）。
    at を渡すと、点とちょうど同じ y の場所（その lane の中）も混ぜる。"""
    out = []
    for _ in range(n):
        r = rng.randrange(40 if lp.kind == "aisle" else 25)
        x = (r + 0.5) * 2.5 + rng.choice((-0.2, 0.2)) if lp.kind == "aisle" else (r + 0.5) * 4.0
        if at and rng.random() < 0.2:
            k, y = rng.choice(at)
            if lp.kind == "aisle":
                x = min(max(k * 2.5 + rng.choice((-1.05, 1.05)), 1.05), 98.95)   # 通路 k の面（端の通路は内側の面）
            else:
                x = (k + 0.5) * 4.0
            out.append((x, y))
        elif rng.random() < 0.3:
            out.append((rng.uniform(0.0, 100.0), rng.choice((0.0, H))))
        else:
            out.append((x, rng.uniform(0.0, H)))
    return out


@pytest.mark.parametrize("kind", ["aisle", "open"])
def test_without_blocks_everything_equals_the_base(kind):
    b = _base()
    new = g.LanePitch(2.5, "aisle", 0.2, last=40) if kind == "aisle" else g.LanePitch(4.0, "open", last=24)
    old = b.LanePitch(2.5, "aisle", 0.2) if kind == "aisle" else b.LanePitch(4.0, "open")
    rng = random.Random(1)
    pts = _points(rng, new, 400)
    for p1, p2 in zip(pts, pts[1:]):
        for n_, o_ in ((new, old), (g.vehicle_lanes(new), b.vehicle_lanes(old))):
            assert g.field_path(p1, p2, H, n_) == b.field_path(p1, p2, H, o_)
            assert g.field_distance(p1, p2, H, n_) == b.field_distance(p1, p2, H, o_)


@pytest.mark.parametrize("kind,robot_only", [("aisle", False), ("aisle", True), ("open", False), ("open", True)])
def test_no_path_crosses_a_block_and_lengths_agree(kind, robot_only):
    rng = random.Random(7)
    for trial in range(30):
        last = 40 if kind == "aisle" else 24
        pts_b, seen = [], set()
        while len(pts_b) < 10:
            k, y = rng.randrange(last + 1), rng.uniform(0.0, H)
            if kind == "aisle" and not robot_only and k in seen:
                continue
            seen.add(k)
            pts_b.append((k, y))
        kw = dict(vblocks=tuple(pts_b)) if robot_only else dict(blocks=tuple(pts_b))
        people = g.LanePitch(2.5, "aisle", 0.2, last=last, **kw) if kind == "aisle" else g.LanePitch(4.0, "open", last=last, **kw)
        plain = g.LanePitch(2.5, "aisle", 0.2, last=last) if kind == "aisle" else g.LanePitch(4.0, "open", last=last)   # 点の無い道
        pts = _points(rng, people, 200, tuple(pts_b))
        for lp, base_lp in ((people, plain), (g.vehicle_lanes(people), g.vehicle_lanes(plain))):
            for p1, p2 in zip(pts, pts[1:]):
                if not g.reachable(p1, H, lp):
                    with pytest.raises(ValueError):
                        g.field_path(p1, p2, H, lp)
                    a = g.handover(p1, H, lp)
                    assert g.field_distance(p1, p2, H, lp) == pytest.approx(abs(p1[1] - a[1]) + g.field_distance(a, p2, H, lp))
                    continue
                path = g.field_path(p1, p2, H, lp)
                end = g.handover(p2, H, lp)
                assert path[0] == p1 and path[-1] == end
                assert all(a[0] == c[0] or a[1] == c[1] for a, c in zip(path, path[1:]))        # 軸に平行
                blocks = lp.blocks
                for a, c in zip(path, path[1:]):
                    if a[0] == c[0]:
                        if kind == "aisle":
                            hit = [y for kk, y in blocks if kk == g.lane_index(a[0], lp)]
                        else:                                                                    # 棚: 帯の内側（境の線の上は通れる）
                            hit = [y for kk, y in blocks if kk * 4.0 + 1e-9 < a[0] < (kk + 1) * 4.0 - 1e-9]
                        # 見張り（道のコードとは別に書く）: 場所ごとに「下にある点の数」が決まる。縦に進む間、この数は変わらない
                        below = lambda q: sum(1 for y in hit if q[1] > y + 1e-9)
                        assert below(a) == below(c)
                    elif kind == "aisle":
                        assert a[1] in (0.0, H) or g.lane_index(a[0], lp) == g.lane_index(c[0], lp)   # 横は枕地か、同じ通路の中
                d = g.field_distance(p1, p2, H, lp)
                assert d == pytest.approx(g._length(path) + abs(p2[1] - end[1]))
                base_path = g.field_path(p1, p2, H, base_lp)
                assert d >= abs(p1[0] - p2[0]) + abs(p1[1] - p2[1]) - 1e-9                       # 縦と横の差より短くはならない
                if end == p2 and not g._crosses(base_path, lp):
                    assert path == base_path                                                     # 越えない道は、点の無い道のまま
                    assert d == g.field_distance(p1, p2, H, base_lp)                             # 長さも 1 ビットも違わない


@pytest.mark.parametrize("kind,robot_only", [("aisle", False), ("aisle", True), ("open", False), ("open", True)])
@pytest.mark.parametrize("step", [0.25, 0.395, 0.07])
def test_walking_tick_by_tick_uses_exactly_the_announced_length(kind, robot_only, step):
    """毎 tick、今いる所から道を出し直して進む（sim と同じ）。残りの長さが、進んだ分だけ減り続けること
    （途中で道が変わって、最初に出した長さより長く・短くならない）。途中の位置が点を越えないこと。"""
    rng = random.Random(11)
    last = 40 if kind == "aisle" else 24
    for trial in range(6):
        pts_b, seen = [], set()
        while len(pts_b) < 10:
            k, y = rng.randrange(last + 1), rng.uniform(1.0, H - 1.0)
            if kind == "aisle" and not robot_only and k in seen:
                continue
            seen.add(k)
            pts_b.append((k, y))
        kw = dict(vblocks=tuple(pts_b)) if robot_only else dict(blocks=tuple(pts_b))
        people = g.LanePitch(2.5, "aisle", 0.2, last=last, **kw) if kind == "aisle" else g.LanePitch(4.0, "open", last=last, **kw)
        pts = _points(rng, people, 40, tuple(pts_b))                       # 点とちょうど同じ y の場所も混ぜる
        for lp in (people, g.vehicle_lanes(people)):
            for p1, p2 in zip(pts, pts[1:]):
                if not g.reachable(p1, H, lp):
                    continue
                end = g.handover(p2, H, lp)
                pos, left = p1, g.field_distance(p1, end, H, lp)
                for _ in range(100000):
                    new, arrived = kin.advance(pos, end, H, step, lp)
                    now = g.field_distance(new, end, H, lp)
                    assert g.reachable(new, H, lp)
                    if arrived:
                        assert new == end and left <= step + 1e-6
                        break
                    assert now == pytest.approx(left - step, abs=1e-6), (p1, p2, pos, new, lp)
                    pos, left = new, now
                else:
                    raise AssertionError("着かない")


def _walk(p1, p2, lp, step):
    """毎 tick 道を出し直して p1 から p2 へ歩き、歩いた長さの合計を返す。"""
    pos, total = p1, 0.0
    for _ in range(100000):
        new, arrived = kin.advance(pos, p2, H, step, lp)
        total += g.field_distance(pos, new, H, lp)
        if arrived:
            return total
        pos = new
    raise AssertionError("着かない")


@pytest.mark.parametrize("step", [0.25, 0.395, 0.07])
def test_walked_length_equals_announced_length_in_the_hard_cases(step):
    # 人: 上の枕地から、下の枕地の上の点へ。今いる畝間 4 に点がある。畝間 5 の手前の面（11.45）を抜ける
    #   0.8 ＋ 0.45 = 1.25（枕地を 10.2 → 11.45）、100（抜ける）、0.45（11.45 → 11.0）。合わせて 101.7
    lp = vsp(blocks=((4, 60.0),))
    assert g.field_distance((10.2, H), (11.0, 0.0), H, lp) == pytest.approx(101.7)
    assert _walk((10.2, H), (11.0, 0.0), lp, step) == pytest.approx(101.7)
    # 棚: 同じ畝の中で点を越える。左の境（8）まで 2、縦に 50、戻って 2
    op = g.LanePitch(4.0, "open", blocks=((2, 50.0),), last=24)
    assert _walk((10.0, 20.0), (10.0, 70.0), op, step) == pytest.approx(54.0)
    # ロボット: 枕地から反対の枕地へ。今いる畝間 4 に点がある。右へ行く時は、最初に通れる畝間 5 の中心（12.5）
    #   2.3 ＋ 100 ＋ 49.5 = 151.8
    v = g.vehicle_lanes(vsp(vblocks=((4, 30.0), (4, 60.0))))
    assert g.field_distance((10.2, 0.0), (62.0, H), H, v) == pytest.approx(151.8)
    assert _walk((10.2, 0.0), (62.0, H), v, step) == pytest.approx(151.8)


def test_a_place_at_the_same_y_as_a_point_is_on_its_lower_side():
    # 点とちょうど同じ y の場所を経由しても、点を越えられない（2 歩で越える抜け道が無い）
    lp = vsp(blocks=((4, 30.0),))
    assert g.field_distance((9.05, 29.0), (9.05, 30.0), H, lp) == pytest.approx(1.0)        # 下からは着ける
    assert g.field_distance((9.05, 30.0), (9.05, 29.0), H, lp) == pytest.approx(1.0)
    # 30 → 31 は越える: 下の枕地へ 30、点の無い通路 3（面 8.55）へ 0.5、上へ 100、戻って 0.5、下へ 69 ＝ 200
    assert g.field_distance((9.05, 30.0), (9.05, 31.0), H, lp) == pytest.approx(200.0)
    assert g.field_distance((9.05, 31.0), (9.05, 30.0), H, lp) == pytest.approx(200.0)
    assert g.field_distance((9.05, 29.0), (9.05, 31.0), H, lp) == pytest.approx(199.0)       # 29 + 0.5 + 100 + 0.5 + 69
    v = g.vehicle_lanes(lp)
    assert g.field_distance((10.0, 29.0), (10.0, 30.0), H, v) == pytest.approx(1.0)
    # 乗り物: 下へ 30、通路 3 の中心 7.5 へ 2.5、上へ 100、戻って 2.5、下へ 69 ＝ 204
    assert g.field_distance((10.0, 30.0), (10.0, 31.0), H, v) == pytest.approx(204.0)
    o = g.LanePitch(4.0, "open", blocks=((2, 30.0),), last=24)                               # 棚: 帯 2（x 8〜12）
    assert g.field_distance((9.0, 29.0), (9.0, 30.0), H, o) == pytest.approx(1.0)
    assert g.field_distance((9.0, 30.0), (9.0, 31.0), H, o) == pytest.approx(3.0)            # 左の境 8 へ 1、上へ 1、戻って 1


def test_handover_toward_takes_the_far_side_only_when_the_vehicle_is_heading_there():
    v = g.vehicle_lanes(vsp(vblocks=((4, 30.0), (4, 80.0))))
    near, far = (8.95, 30.0 - SIDE), (8.95, 80.0 + SIDE)
    p = (8.95, 40.0)                                                       # 下まで 10、上まで 40 → 近いのは下
    assert g.handover_toward(p, H, v, None) == near
    assert g.handover_toward(p, H, v, near) == near
    assert g.handover_toward(p, H, v, far) == far                          # 乗り物が上の側へ向かっている
    assert g.handover_toward(p, H, v, (11.05, 80.0 + SIDE)) == far         # 同じ通路の向かいの面でも、同じ側
    assert g.handover_toward(p, H, v, (13.55, 80.0 + SIDE)) == near        # 別の通路（5）の行き先は見ない
    assert g.handover_toward(p, H, v, (8.95, 90.0)) == near                # 渡す場所でない行き先は見ない
    assert g.handover_toward((8.95, 20.0), H, v, far) == (8.95, 20.0)      # 入れる場所は、そのまま
    assert g.handover_toward(p, H, vsp(vblocks=((4, 30.0), (4, 80.0))), far) == p   # 人の値（越えられる）は、そのまま


def test_blocks_below_counts_the_points_under_a_place():
    lp = vsp(blocks=((4, 30.0),))
    assert [g.blocks_below((9.05, y), lp) for y in (29.0, 30.0, 30.5, 99.0)] == [0, 0, 1, 1]   # 点と同じ y は下の側
    assert g.blocks_below((6.55, 50.0), lp) == 0                           # 通路 3 には点が無い
    assert g.blocks_below((9.05, 50.0), vsp()) == 0                        # 通れない所が無い値
    o = g.LanePitch(4.0, "open", blocks=((2, 30.0), (2, 60.0)), last=24)   # 棚: 帯 2（x 8〜12）に 2 つ
    assert [g.blocks_below((10.0, y), o) for y in (10.0, 30.0, 45.0, 60.0, 61.0)] == [0, 0, 1, 1, 2]
    assert g.blocks_below((8.0, 45.0), o) == 0                             # 帯の境の線の上
    assert g.blocks_below((14.0, 45.0), o) == 0                            # 隣の帯


def _shortest_by_hand(p1, p2, lp):
    """越えない道の中でいちばん短い長さを、道のコードを使わずに出す（垣根。見張り用）。

    場所ごとに「下にある点の数」b と、その通路の点の数 n が決まる。下の枕地へ出られるのは b = 0、上の枕地へは b = n。
    候補: (1) 同じ通路で b が同じなら、直接。(2) 同じ枕地へ出て、横に動いて入る。(3) 片方の枕地へ出て、点の無い通路を
    抜けて（畝の長さ H）、反対の枕地から入る。抜ける x は、乗り物は通路の中心、人は通路の中のどこでも（細かく刻んで試す）。
    """
    rw, wall = float(lp), lp.wall
    ys = {}
    for k, y in lp.blocks:
        ys.setdefault(k, []).append(y)

    def state(p):                       # (枕地か, 通路, 下にある点の数, その通路の点の数, 畝に沿って進む x, そこまでの横の動き)
        if p[1] <= 1e-9 or p[1] >= H - 1e-9:
            return (0.0 if p[1] <= 1e-9 else H), None, 0, 0, p[0], 0.0
        k = round(p[0] / rw)
        x = k * rw if lp.center else p[0]
        return None, k, sum(1 for y in ys.get(k, []) if p[1] > y + 1e-9), len(ys.get(k, [])), x, abs(p[0] - x)

    (h1, k1, b1, n1, x1, s1), (h2, k2, b2, n2, x2, s2) = state(p1), state(p2)

    def to_line(h, hh, b, n, y):        # 枕地 hh へ出る畝沿いの長さ（出られなければ None）
        if h is not None:
            return 0.0 if h == hh else None
        if hh == 0.0:
            return y if b == 0 else None
        return H - y if b == n else None

    best = []
    if h1 is None and h2 is None and k1 == k2 and b1 == b2:
        best.append(abs(p1[1] - p2[1]) + (abs(p1[0] - p2[0]) if not lp.center or abs(p1[1] - p2[1]) <= 1e-9
                                          else s1 + s2))
    if h1 is not None and h1 == h2:
        best.append(abs(p1[0] - p2[0]))
    for hh in (0.0, H):
        a, c = to_line(h1, hh, b1, n1, p1[1]), to_line(h2, hh, b2, n2, p2[1])
        if a is not None and c is not None and not (h1 is not None and h2 is not None):
            best.append(s1 + a + abs(x1 - x2) + c + s2)
    half = rw / 2 - max(wall, 2e-9)
    for ha, hb in ((0.0, H), (H, 0.0)):
        a, c = to_line(h1, ha, b1, n1, p1[1]), to_line(h2, hb, b2, n2, p2[1])
        if a is None or c is None:
            continue
        for j in range(lp.last + 1):
            if j in ys:
                continue
            xs = [j * rw] if lp.center else [j * rw - half + i * (2 * half) / 200 for i in range(201)] + [
                min(max(v, j * rw - half), j * rw + half) for v in (x1, x2)]
            best.append(s1 + a + min(abs(x1 - x) + abs(x - x2) for x in xs) + H + c + s2)
    return min(best)


@pytest.mark.parametrize("robot_only", [False, True])
def test_the_detour_is_the_shortest_way_that_crosses_no_point(robot_only):
    rng = random.Random(23)
    n_cut = 0
    for trial in range(40):
        pts_b, seen = [], set()
        while len(pts_b) < 12:
            k, y = rng.randrange(41), rng.uniform(1.0, H - 1.0)
            if not robot_only and k in seen:
                continue
            seen.add(k)
            pts_b.append((k, y))
        people = vsp(**(dict(vblocks=tuple(pts_b)) if robot_only else dict(blocks=tuple(pts_b))))
        pts = _points(rng, people, 120, tuple(pts_b))
        for lp, base_lp in ((people, vsp()), (g.vehicle_lanes(people), g.vehicle_lanes(vsp()))):   # 比べる相手は点の無い道
            if not lp.blocks:
                continue
            for p1, p2 in zip(pts, pts[1:]):
                if g.in_canopy(p1[0], lp) or g.in_canopy(p2[0], lp):
                    continue                                     # 枕地の上で樹冠の線の真下にいる点は、見張りの式に入れていない
                if not (g.reachable(p1, H, lp) and g.reachable(p2, H, lp)):
                    continue
                d = g.field_distance(p1, p2, H, lp)
                want = _shortest_by_hand(p1, p2, lp)
                if g._crosses(g.field_path(p1, p2, H, base_lp), lp):
                    n_cut += 1
                    assert d == pytest.approx(want, abs=1e-6), (p1, p2, lp)     # 回り道は、越えない中でいちばん短い
                else:
                    assert d >= want - 1e-6                                     # 今の道のままの時も、これより短くはない
    assert n_cut > 200                                                          # 回り道が実際に何度も出ている


def test_the_sidestep_under_an_open_trellis_is_the_shortest_way():
    """横切れる棚: 縦と横の差（|dx| + |dy|）より長くなるのは、2 点が同じ帯の内側にあって、間に点がある時だけ。
    その時は、帯の左か右の境を回る短い方。式は、道のコードを使わずに書く。"""
    rng = random.Random(29)
    n_cut = 0
    for trial in range(40):
        pts_b = [(rng.randrange(25), rng.uniform(1.0, H - 1.0)) for _ in range(12)]
        lp = g.LanePitch(4.0, "open", blocks=tuple(pts_b), last=24)
        pts = _points(rng, lp, 150, tuple(pts_b)) + [(rng.uniform(0.0, 100.0), rng.uniform(0.0, H)) for _ in range(150)]
        rng.shuffle(pts)
        for p1, p2 in zip(pts, pts[1:]):
            want = abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])
            k1, k2 = int(p1[0] // 4.0), int(p2[0] // 4.0)
            inside = lambda x, k: k * 4.0 + 1e-9 < x < (k + 1) * 4.0 - 1e-9
            below = lambda p, k: sum(1 for kk, y in pts_b if kk == k and p[1] > y + 1e-9)
            if k1 == k2 and inside(p1[0], k1) and inside(p2[0], k1) and below(p1, k1) != below(p2, k1):
                n_cut += 1
                want = abs(p1[1] - p2[1]) + min(abs(p1[0] - e) + abs(e - p2[0]) for e in (k1 * 4.0, (k1 + 1) * 4.0))
            assert g.field_distance(p1, p2, H, lp) == pytest.approx(want, abs=1e-9), (p1, p2)
    assert n_cut > 50
