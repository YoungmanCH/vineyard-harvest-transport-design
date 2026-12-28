"""cea21: 条件・置き方の入口・仕立て・収穫の単位・見込み・箱ごとの記録（計画 §6.8）。

期待値は計画書の手計算。見込みの世界は、垣根の通路 2（x = 3.3 の面。通路の中心は x = 4.0）の上に組む。
畝幅 2 m・樹冠の半分 0.3 m・畝の長さ 100 m。箱は 10 kg、歩く 1 m/s、箱を持って歩く 0.5 m/s、平均の収量 1 kg/m。
"""
from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import pytest

from src.config.conditions import _blocks, build_conditions
from src.config.loader import load_setup, load_training_specs
from src.config.schema import ConditionSpec
from src.domain import blocks, geometry, layout
from src.domain.condition import BlocksSpec
from src.domain.models.bunch import Bunch
from src.domain.models.field import Field
from src.domain.training import get_topology, lane_pitch_of, unit_pitch_of
from src.domain.units import HarvestUnit, _split, build_units
from src.sim_rt import predict
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.state import P, PickerRT, RobotRT, UnitBoard, World

SIDE = 1e-6            # 渡す場所は、点のこれだけ外側（geometry._STEP_SIDE）


# ===== 条件（BlocksSpec・設定からの変換） =====
def test_blocks_spec_takes_one_way_of_placing():
    assert BlocksSpec("robot", per_ha=5, seed=1).at == ()
    assert BlocksSpec("both", at=((4, 30.0),)).per_ha == 0.0
    assert BlocksSpec("split", per_ha=5, seed=1).kind == "split"                     # 分けるだけ（both と比べる相手）
    for bad in (dict(kind="none", per_ha=5), dict(kind="robot"), dict(kind="robot", per_ha=5, at=((1, 2.0),)),
                dict(kind="robot", per_ha=-1.0), dict(kind="both", at=((1, 2.0),), seed=2)):
        with pytest.raises(ValueError):
            BlocksSpec(**bad)


def _c(**kw):
    base = dict(name="X", blocks_kind=None, blocks_per_ha=None, blocks_seed=None, blocks_at=None)
    return SimpleNamespace(**{**base, **kw})


def test_setup_fields_become_a_blocks_spec():
    assert _blocks(_c()) is None
    assert _blocks(_c(blocks_kind="robot", blocks_per_ha=5.0, blocks_seed=2)) == BlocksSpec("robot", 5.0, 2)
    assert _blocks(_c(blocks_kind="both", blocks_at=[(4, 30.0), (7, 55.5)])) == BlocksSpec("both", at=((4, 30.0), (7, 55.5)))
    for bad in (dict(blocks_per_ha=5.0), dict(blocks_seed=1), dict(blocks_at=[(1, 2.0)]),          # 種類が無い
                dict(blocks_kind="robot"),                                                          # 置き方が無い
                dict(blocks_kind="robot", blocks_per_ha=5.0, blocks_seed=1, blocks_at=[(1, 2.0)]),  # 両方
                dict(blocks_kind="robot", blocks_per_ha=5.0),                                       # 種が無い
                dict(blocks_kind="robot", blocks_at=[(1, 2.0)], blocks_seed=1),                     # 手で書く点に種
                dict(blocks_kind="robot", blocks_at=[])):                                           # 点が無い
        with pytest.raises(ValueError):
            _blocks(_c(**bad))


def test_setup_schema_reads_the_fields():
    row = dict(name="X", scale="中", width=100.0, length=100.0, pickers=5, robots=2)
    c = ConditionSpec(**row, blocks_kind="robot", blocks_at=[[4, 30.0], [4, 80.0]])
    assert c.blocks_at == [(4, 30.0), (4, 80.0)] and c.blocks_per_ha is None
    assert ConditionSpec(**row).blocks_kind is None
    assert ConditionSpec(**row, blocks_kind="split", blocks_per_ha=2, blocks_seed=1).blocks_kind == "split"
    for bad in (dict(blocks_kind="people"), dict(blocks_kind="robot", blocks_per_ha=0),
                dict(blocks_kind="robot", blocks_per_ha=2, blocks_seed=0),
                dict(blocks_kind="robot", blocks_at=[[4.5, 30.0]])):
        with pytest.raises(ValueError):
            ConditionSpec(**row, **bad)


# ===== 置き方の入口（手で書いた点の検査・LanePitch への引数） =====
def test_hand_written_points_are_checked():
    ok = ((4, 30.0), (4, 80.0), (2, 55.5))
    assert blocks.checked(ok, 5, 100.0, one_per_lane=False) == ok
    for bad, one in ((((6, 30.0),), False), (((-1, 30.0),), False),                 # 番号が範囲の外
                     (((4, 0.001),), False), (((4, 99.999),), False),               # 枕地から 0.001 m 以内
                     (((4, 30.0), (4, 30.0)), False),                               # 同じ点
                     (((4, 30.0), (4, 80.0)), True),                                # 1 つの畝間に 2 つ
                     (tuple((k, 30.0) for k in range(6)), False)):                  # 点の無い lane が無い
        with pytest.raises(ValueError):
            blocks.checked(bad, 5, 100.0, one_per_lane=one)
    assert blocks.checked(((4, 0.0011), (4, 99.9989)), 5, 100.0, one_per_lane=False)   # 0.001 m より離れていれば通る
    with pytest.raises(ValueError):
        blocks.checked(((4.5, 30.0),), 5, 100.0, one_per_lane=False)                # 番号が整数でない


def test_lane_args_by_kind():
    assert blocks.lane_args(None, 40, 100.0, 100.0, aisle=True) == {}
    both = blocks.lane_args(BlocksSpec("both", 10, 1), 40, 100.0, 100.0, aisle=True)
    assert both == {"blocks": blocks.place(10, 40, 100.0, 1, one_per_lane=True), "last": 40}
    robot = blocks.lane_args(BlocksSpec("robot", 10, 1), 40, 100.0, 100.0, aisle=True)
    assert robot == {"vblocks": blocks.place(10, 40, 100.0, 1, one_per_lane=False), "last": 40}
    shelf = blocks.lane_args(BlocksSpec("both", 10, 1), 24, 100.0, 100.0, aisle=False)       # 棚は 1 つの畝に 2 つあってよい
    assert shelf == {"blocks": blocks.place(10, 24, 100.0, 1, one_per_lane=False), "last": 24}
    hand = blocks.lane_args(BlocksSpec("robot", at=((4, 30.0), (4, 80.0))), 40, 100.0, 100.0, aisle=True)
    assert hand == {"vblocks": ((4, 30.0), (4, 80.0)), "last": 40}
    assert blocks.lane_args(BlocksSpec("split", 10, 1), 40, 100.0, 100.0, aisle=True) == {}   # 分けるだけは、道に点を入れない
    # 60 m × 40 m = 0.24 ha。2 か所/ha × 0.24 = 0.48 → 0 か所
    assert blocks.lane_args(BlocksSpec("robot", 2, 1), 24, 60.0, 40.0, aisle=True) == {"vblocks": (), "last": 24}


# ===== 仕立て（lane_pitch）。M3 = 100 m × 100 m。垣根は畝間 2.5 m で 40 畝、棚は 4 m で 25 畝 =====
SPEC = load_setup("cea19_crop_unevenness")
TR = load_training_specs("cea19_crop_unevenness")


def _m3(training: str, spec: BlocksSpec | None):
    cond = build_conditions(SPEC, TR, training)["M3"]
    return dataclasses.replace(cond, blocks=spec)


def test_lane_pitch_carries_the_points():
    plain = lane_pitch_of(_m3("vsp", None))
    assert plain.blocks == () and plain.vblocks == () and plain.last == -1
    assert repr(plain) == repr(geometry.LanePitch(2.5, "aisle", wall=0.2))            # 条件に無ければ、従来の値
    both = lane_pitch_of(_m3("vsp", BlocksSpec("both", 10, 1)))
    assert both.blocks == tuple(sorted(blocks.place(10, 40, 100.0, 1, one_per_lane=True)))
    assert both.vblocks == () and both.last == 40 and len({k for k, _y in both.blocks}) == 10
    robot = lane_pitch_of(_m3("vsp", BlocksSpec("robot", 10, 1)))
    assert robot.blocks == () and robot.vblocks == tuple(sorted(blocks.place(10, 40, 100.0, 1, one_per_lane=False)))
    assert geometry.vehicle_lanes(robot).blocks == robot.vblocks                      # ロボットの道は、その点を避ける
    shelf = lane_pitch_of(_m3("overhead", BlocksSpec("robot", 10, 2)))
    assert shelf.kind == "open" and shelf.last == 24
    assert shelf.vblocks == tuple(sorted(blocks.place(10, 24, 100.0, 2, one_per_lane=False)))
    hand = lane_pitch_of(_m3("vsp", BlocksSpec("robot", at=((4, 30.0), (4, 80.0)))))
    assert hand.vblocks == ((4, 30.0), (4, 80.0))
    assert not geometry.reachable((10.5, 50.0), 100.0, geometry.vehicle_lanes(hand))  # 通路 4（中心 x = 10）の 30〜80 は入れない
    assert geometry.reachable((10.5, 50.0), 100.0, hand)                              # 人は入れる
    split = lane_pitch_of(_m3("vsp", BlocksSpec("split", 10, 1)))
    assert repr(split) == repr(plain) and split.last == -1                            # 分けるだけの道は、点の無い値と同じ


@pytest.mark.parametrize("training", ["vsp", "overhead"])
def test_unit_pitch_of_gives_the_points_of_both_only_to_split(training):
    """単位を分ける道の値: 分けるだけ = 同じ数・種の both の道の値。ほかの種類と 0 か所は、世界の道の値そのもの。"""
    for spec in (None, BlocksSpec("robot", 10, 1), BlocksSpec("both", 10, 1)):
        cond = _m3(training, spec)
        lanes = lane_pitch_of(cond)
        assert unit_pitch_of(cond, lanes) is lanes
    split = _m3(training, BlocksSpec("split", 10, 2))
    got = unit_pitch_of(split, lane_pitch_of(split))
    want = lane_pitch_of(_m3(training, BlocksSpec("both", 10, 2)))
    assert repr(got) == repr(want) and got.blocks == want.blocks and got.blocks != ()


def test_lane_pitch_refuses_what_cannot_be_combined():
    with pytest.raises(ValueError):                                                   # 番号が範囲の外（垣根は 0〜40）
        lane_pitch_of(_m3("vsp", BlocksSpec("robot", at=((41, 30.0),))))
    with pytest.raises(ValueError):                                                   # 棚は 0〜24
        lane_pitch_of(_m3("overhead", BlocksSpec("robot", at=((25, 30.0),))))
    with pytest.raises(ValueError):                                                   # 垣根の「人もロボットも」は 1 つの畝間に 1 つ
        lane_pitch_of(_m3("vsp", BlocksSpec("both", at=((4, 30.0), (4, 80.0)))))
    closed = _m3("overhead", BlocksSpec("robot", 2, 1))                               # 横切れない棚
    closed = dataclasses.replace(closed, training=dataclasses.replace(closed.training, robot_cross_rows=False))
    lp = lane_pitch_of(closed)                                                        # cea15 F24: 一緒に使える
    assert lp.kind == "row" and len(lp.vblocks) == 2 and lp.last == 24
    aisle = _m3("vsp", BlocksSpec("robot", 2, 1))                                     # 横断用の通路がある圃場
    aisle = dataclasses.replace(aisle, field=dataclasses.replace(aisle.field, aisles=(50.0,)))
    lp = lane_pitch_of(aisle)                                                         # cea15 F24: 一緒に使える
    assert lp.aisles == (50.0,) and len(lp.vblocks) == 2


# ===== 収穫の単位を、人が越えられない点で分ける =====
def _line(x: float, ys) -> HarvestUnit:
    b = tuple(Bunch(x, y, 0.5) for y in ys)
    return HarvestUnit((1, 1), b, (b[0].x, b[0].y), (b[-1].x, b[-1].y))


def test_split_groups_bunches_by_the_points_below_them():
    lanes = geometry.LanePitch(2.0, "aisle", wall=0.3, blocks=((2, 30.0),), last=5)
    unit = _line(3.3, (10.0, 20.0, 30.0, 40.0, 50.0))                # 通路 2（x = 3.3〜4.7）の面。点は y = 30
    low, high = _split(unit, lanes)
    assert [b.y for b in low.bunches] == [10.0, 20.0, 30.0]          # 点と同じ y の房は、下の単位
    assert [b.y for b in high.bunches] == [40.0, 50.0]
    assert (low.near, low.far, high.near, high.far) == ((3.3, 10.0), (3.3, 30.0), (3.3, 40.0), (3.3, 50.0))
    assert low.key == high.key == (1, 1)
    down = _split(_line(3.3, (50.0, 40.0, 30.0, 20.0, 10.0)), lanes)     # 房の並びが上からでも、単位の並びは下から。房の順は元のまま
    assert [[b.y for b in u.bunches] for u in down] == [[30.0, 20.0, 10.0], [50.0, 40.0]]
    assert _split(unit, None) == [unit]                               # 道の値を受けない
    assert _split(_line(5.3, (10.0, 50.0)), lanes) == [_line(5.3, (10.0, 50.0))]   # 別の通路（3）の面
    assert _split(_line(3.3, (40.0, 50.0)), lanes) == [_line(3.3, (40.0, 50.0))]   # 点の片側だけ
    robot = geometry.LanePitch(2.0, "aisle", wall=0.3, vblocks=((2, 30.0),), last=5)
    assert _split(unit, robot) == [unit]                              # ロボットだけの点では分けない
    shelf = geometry.LanePitch(4.0, "open", blocks=((0, 30.0), (0, 45.0)), last=3)
    three = _split(_line(2.0, (10.0, 20.0, 30.0, 40.0, 50.0)), shelf)     # 棚の畝 0（x = 0〜4）に点が 2 つ
    assert [[b.y for b in u.bunches] for u in three] == [[10.0, 20.0, 30.0], [40.0], [50.0]]


def _units(training: str, spec: BlocksSpec | None, with_lanes: bool = True):
    cond = _m3(training, spec)
    planting = layout.build_planting(cond, get_topology(cond.training.topology).vine_lines(cond))
    return build_units(planting, cond, lane_pitch_of(cond) if with_lanes else None)


@pytest.mark.parametrize("training", ["vsp", "overhead"])
def test_units_are_unchanged_without_people_points(training):
    base = _units(training, None, with_lanes=False)
    assert _units(training, None) == base                                       # 点が無い
    assert _units(training, BlocksSpec("robot", 10, 1)) == base                 # ロボットだけの点
    assert _units(training, BlocksSpec("both", 10, 1), with_lanes=False) == base    # 道の値を渡さない


def test_vsp_units_split_at_a_point_on_both_faces_of_the_aisle():
    base = _units("vsp", None)
    got = _units("vsp", BlocksSpec("both", at=((4, 30.0),)))          # 通路 4（中心 x = 10.0）。面は 畝 3 の右（8.95）と 畝 4 の左（11.05）
    assert len(got) == len(base) + 2
    cut = [u for u in got if u.key in ((3, 1), (4, 0))]
    assert [u.key for u in cut] == [(3, 1), (3, 1), (4, 0), (4, 0)]
    for low, high in (cut[:2], cut[2:]):
        assert max(b.y for b in low.bunches) <= 30.0 < min(b.y for b in high.bunches)
        whole = next(u for u in base if u.key == low.key)
        assert low.bunches + high.bunches == whole.bunches               # 房は減らず、順も同じ（下から）
    assert [u for u in got if u.key not in ((3, 1), (4, 0))] == [u for u in base if u.key not in ((3, 1), (4, 0))]


def test_overhead_units_split_into_three_with_two_points_in_a_row():
    base = _units("overhead", None)
    got = _units("overhead", BlocksSpec("both", at=((4, 30.0), (4, 60.0))))     # 畝 4（x = 16〜20）
    assert len(got) == len(base) + 2
    a, b, c = [u for u in got if u.key == (4, 0)]
    assert max(x.y for x in a.bunches) <= 30.0 < min(x.y for x in b.bunches)
    assert max(x.y for x in b.bunches) <= 60.0 < min(x.y for x in c.bunches)
    assert a.bunches + b.bunches + c.bunches == next(u for u in base if u.key == (4, 0)).bunches


@pytest.mark.parametrize("training", ["vsp", "overhead"])
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("n", [2, 5, 10])
def test_split_fields_have_the_units_of_both_and_the_paths_of_none(training, seed, n):
    """本番の「分けるだけ」の区画（2/5/10 か所・種 1〜3）。単位の数・房の並びは同じ置き方の both と同じ。
    人とロボットの道の値は、0 か所の区画と同じ（どこでも基準と同じ道で通れる）。"""
    from src.sim_rt import runner
    phys = _phys_m3()
    def world(spec):
        return runner.build_world(_m3(training, spec), phys, u=0.1, seed=0, harvest_mode="adjacent")
    split, both, none = world(BlocksSpec("split", n, seed)), world(BlocksSpec("both", n, seed)), world(None)
    def rows(w):
        return [(u.key, u.near, u.far, tuple((b.x, b.y, b.mass) for b in u.bunches)) for u in w.board.units]
    assert rows(split) == rows(both) and len(split.board.units) > len(none.board.units)
    assert repr(split.lane_pitch) == repr(none.lane_pitch) and repr(split.vehicle_pitch) == repr(none.vehicle_pitch)
    assert [p.rate_kg_s for p in split.pickers] == [p.rate_kg_s for p in none.pickers]   # 摘む手の速さも基準と同じ


def _phys_m3():
    from src.experiment.kappa_sweep import tree_setup
    return tree_setup(SPEC, "adjacent", 0.5, 0.10, 5)


@pytest.mark.parametrize("training", ["vsp", "overhead"])
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("n", [2, 5, 10])
def test_units_of_the_planned_fields(training, seed, n):
    """本番の区画（人もロボットも・2/5/10 か所・種 1〜3）。どの単位も点をまたがず、房は 1 つも減らない。"""
    cond = _m3(training, BlocksSpec("both", n, seed))
    lanes = lane_pitch_of(cond)
    base, got = _units(training, None), _units(training, BlocksSpec("both", n, seed))
    assert sorted((b.x, b.y, b.mass) for u in got for b in u.bunches) == sorted((b.x, b.y, b.mass) for u in base for b in u.bunches)
    rw = float(lanes)
    extra = 0
    for u in base:                                      # シミュレーターの関数を使わずに、分かれる数を数える
        x = u.bunches[0].x
        k = round(x / rw) if training == "vsp" else int(x // rw)      # 垣根: いちばん近い通路の中心。棚: 畝の帯
        ys = [y for kk, y in lanes.blocks if kk == k]
        sides = {sum(1 for y in ys if b.y > y + 1e-9) for b in u.bunches}
        extra += len(sides) - 1
    assert len(got) == len(base) + extra and extra >= 1
    for u in got:                                       # 単位の中の移動は、点を越えない（縦にまっすぐ歩ける）
        d = geometry.field_distance(u.near, u.far, cond.field.H, lanes)
        assert d == pytest.approx(abs(u.near[1] - u.far[1]))


# ===== 見込み（predict.forecast） =====
X = 3.3
LANES = geometry.LanePitch(2.0, "aisle", wall=0.3, vblocks=((2, 30.0), (2, 50.0)), last=5)
FREE = geometry.LanePitch(2.0, "aisle", wall=0.3)
UNIT = HarvestUnit((1, 1), (Bunch(X, 10.0, 0.0), Bunch(X, 80.0, 0.0)), (X, 10.0), (X, 80.0))


def _phys():
    return SimpleNamespace(picker=SimpleNamespace(walk_speed_mean=1.0, carry_speed_factor=0.5),
                           dispatch=SimpleNamespace(help_harvest="none"))


def _world(p: PickerRT, robots=(), lanes=LANES) -> World:
    return World(field=Field(10.0, 100.0), box_kg=10.0, pickers=(p,), robots=tuple(robots), lane_pitch=lanes,
                 board=UnitBoard(units=(UNIT,), taken=[True]), yield_per_m=2.0)
    # 見込み（土台 5b402a1 の predict._forecast の 5）: 今の単位でまだ摘める量 ＝ 今の房の残り 1 kg ＋ 2 kg/m × 残りの長さ
    #   ×（房 2 − 単位 1）÷ 房 2。1 m あたり 1 kg なので、満杯の場所は「空き − 1 kg」m 先


def _picker(y: float, crate: float, **kw) -> PickerRT:
    return PickerRT(**{**dict(pos=(X, y), seq=UNIT.bunches, i=1, crate_kg=crate, pick_left=1.0, phase=P.PICKING), **kw})


def _fc(f: predict.Forecast):
    return (f.dt, f.place[0], f.place[1], f.last)


def test_forecast_moves_an_enclosed_place_to_the_handover():
    # (3.3, 32)・箱 4 kg。空き 6 kg ÷ 0.5 = 12 s、5 m 先の y = 37 は入れない区間（30〜50）。
    # 近い渡す場所は下（30 − 0.000001。7.000001 m）。箱を持って 0.5 m/s で 14.000002 s
    f = predict.forecast(_world(_picker(32.0, 4.0)), _phys(), 0, 0.5)
    assert _fc(f) == pytest.approx((12.0 + 14.000002, X, 30.0 - SIDE, False), abs=1e-9)


def test_forecast_follows_the_side_the_robot_is_heading_to():
    far = RobotRT(pos=(0.0, 0.0), serving=0, goal=(4.0, 50.0 + SIDE))        # 同じ通路の、上の渡す場所へ向かっている
    f = predict.forecast(_world(_picker(32.0, 4.0), [far]), _phys(), 0, 0.5)
    assert _fc(f) == pytest.approx((12.0 + 26.000002, X, 50.0 + SIDE, False), abs=1e-9)   # 上まで 13.000001 m
    other = RobotRT(pos=(0.0, 0.0), serving=0, goal=(6.0, 50.0 + SIDE))      # 別の通路（3）へ向かっている
    g = predict.forecast(_world(_picker(32.0, 4.0), [other]), _phys(), 0, 0.5)
    assert _fc(g) == pytest.approx((26.000002, X, 30.0 - SIDE, False), abs=1e-9)
    stranger = RobotRT(pos=(0.0, 0.0), serving=1, goal=(4.0, 50.0 + SIDE))   # ほかの人を担当している
    h = predict.forecast(_world(_picker(32.0, 4.0), [stranger]), _phys(), 0, 0.5)
    assert _fc(h) == pytest.approx((26.000002, X, 30.0 - SIDE, False), abs=1e-9)


def test_forecast_keeps_a_place_the_robot_can_enter():
    w = _world(_picker(12.0, 4.0))                                         # 5 m 先の y = 17 は、下の枕地から入れる
    assert _fc(predict.forecast(w, _phys(), 0, 0.5)) == pytest.approx((12.0, X, 17.0, False))
    edge = _world(_picker(25.0, 4.0))                                      # 5 m 先がちょうど点の y = 30。点と同じ y は下の側で、入れる
    assert _fc(predict.forecast(edge, _phys(), 0, 0.5)) == pytest.approx((12.0, X, 30.0, False))
    assert math.isinf(predict.forecast(w, _phys(), 0, 0.0).dt)             # 速さ 0 は、ロボットが要らない


def test_forecast_of_a_picker_carrying_to_the_step():
    p = _picker(33.0, 10.0, phase=P.STEP_OUT, home=(X, 38.0), hand=(X, 30.0 - SIDE))
    f = predict.forecast(_world(p), _phys(), 0, 0.5)                       # 残り 3.000001 m ÷ 0.5
    assert _fc(f) == pytest.approx((6.000002, X, 30.0 - SIDE, False), abs=1e-9)
    q = _picker(33.0, 6.0, phase=P.STEP_OUT, home=(X, 38.0), hand=(X, 30.0 - SIDE))    # 端数の箱
    assert predict.forecast(_world(q), _phys(), 0, 0.5).last


def test_forecast_after_the_step_starts_from_the_fill_place():
    # 渡す場所（30 − 0.000001）で交換中（残り 7 s）。元の場所は y = 38。戻り 8.000001 s。
    # そこから 10 kg（20 s）。今の房の残り 1 kg の後、9 m 先の y = 47。入れない区間で、近いのは上（50 + 0.000001。
    # 3.000001 m → 6.000002 s）
    p = _picker(30.0 - SIDE, 0.0, phase=P.EXCHANGING, busy_s=7.0, home=(X, 38.0))
    f = predict.forecast(_world(p), _phys(), 0, 0.5)
    assert _fc(f) == pytest.approx((7.0 + 8.000001 + 20.0 + 6.000002, X, 50.0 + SIDE, False), abs=1e-9)
    q = _picker(34.0, 0.0, phase=P.STEP_BACK, home=(X, 38.0))              # 戻っている途中（あと 4 m）
    g = predict.forecast(_world(q), _phys(), 0, 0.5)
    assert _fc(g) == pytest.approx((4.0 + 20.0 + 6.000002, X, 50.0 + SIDE, False), abs=1e-9)
    # 戻らない時（元の場所を持たない）は、今いる渡す場所から見込む。9 m 先の y = 39 − 0.000001 は入れない。
    # 近いのは下（9 m。上は 11.000002 m）。箱を持って 18 s
    r = _picker(30.0 - SIDE, 0.0, phase=P.EXCHANGING, busy_s=7.0)
    h = predict.forecast(_world(r), _phys(), 0, 0.5)
    assert _fc(h) == pytest.approx((7.0 + 20.0 + 18.0, X, 30.0 - SIDE, False), abs=1e-9)


@pytest.mark.parametrize("p", [
    _picker(32.0, 4.0), _picker(12.0, 0.0), _picker(70.0, 9.0),
    _picker(30.0, 0.0, phase=P.EXCHANGING, busy_s=7.0),
    PickerRT(pos=(0.0, 0.0), seq=UNIT.bunches, i=0, phase=P.MOVING),
])
def test_forecast_is_the_base_forecast_without_points(p):
    w = _world(p, lanes=FREE)
    assert predict.forecast(w, _phys(), 0, 0.5) == predict._forecast(w, _phys(), 0, 0.5)


def test_serving_goal_and_hand_for():
    r = RobotRT(pos=(0.0, 0.0), serving=0, goal=(4.0, 50.0 + SIDE))
    w = _world(_picker(38.0, 10.0), [RobotRT(pos=(0.0, 0.0)), r])
    assert predict.serving_goal(w, 0) == (4.0, 50.0 + SIDE) and predict.serving_goal(w, 1) is None
    assert predict.hand_for(w, 0, (X, 38.0)) == (X, 50.0 + SIDE)
    assert predict.hand_for(w, 0, (X, 60.0)) == (X, 60.0)                  # 入れる場所は、そのまま
    r.goal = None                                                          # 満杯の後に出たロボットは、行き先を持たない
    assert predict.hand_for(w, 0, (X, 38.0)) == (X, 30.0 - SIDE)


# ===== 箱ごとの記録 =====
def _capture(rec: CrateEventRecorder, p: PickerRT, t: float, **kw) -> None:
    for k, v in kw.items():
        setattr(p, k, v)
    rec.capture(SimpleNamespace(pickers=(p,)), t)


def test_crate_event_covers_the_walk_to_the_step_and_back():
    p, rec = PickerRT(pos=(X, 38.0), seq=UNIT.bunches, phase=P.PICKING), CrateEventRecorder()
    _capture(rec, p, 0.0)
    _capture(rec, p, 10.0, phase=P.STEP_OUT, home=(X, 38.0), hand=(X, 30.0 - SIDE), pos=(X, 37.75))
    _capture(rec, p, 26.0, phase=P.WAITING, pos=(X, 30.0 - SIDE), hand=None)
    _capture(rec, p, 40.0, phase=P.EXCHANGING)
    _capture(rec, p, 50.0, phase=P.STEP_BACK)
    assert rec.events == []
    _capture(rec, p, 58.0, phase=P.PICKING, pos=(X, 38.0), home=None, resumed=1)
    (e,) = rec.events
    assert (e.t_full, e.t_done, e.mode, e.fill_x, e.fill_y) == (10.0, 58.0, "robot", X, 38.0)   # 満杯の場所は元の場所
    assert e.downtime_s == 48.0                                           # 段差へ運ぶ・待つ・交換・戻るの全部


def test_crate_event_of_self_carry_after_the_step():
    p, rec = PickerRT(pos=(X, 38.0), seq=UNIT.bunches, phase=P.PICKING), CrateEventRecorder()
    _capture(rec, p, 0.0)
    _capture(rec, p, 10.0, phase=P.WAITING, pos=(X, 30.0 - SIDE), home=(X, 38.0))    # 1 tick のうちに段差に着いて待った
    _capture(rec, p, 20.0, phase=P.SELF_TO_DEPOT)                                    # 待つより速いので、自分で運ぶ
    _capture(rec, p, 90.0, phase=P.PICKING, pos=(X, 38.0), home=None, resumed=1)
    (e,) = rec.events
    assert (e.t_full, e.t_done, e.mode, e.fill_x, e.fill_y) == (10.0, 90.0, "self", X, 38.0)


def test_crate_event_of_plain_self_carry_keeps_the_base_place():
    p, rec = PickerRT(pos=(X, 38.0), seq=UNIT.bunches, phase=P.PICKING), CrateEventRecorder()
    _capture(rec, p, 0.0)
    _capture(rec, p, 10.0, phase=P.SELF_TO_DEPOT, home=(X, 38.0), pos=(X, 37.6))     # 従来: 開く tick の終わりにいる場所
    _capture(rec, p, 90.0, phase=P.PICKING, pos=(X, 38.0), home=None, resumed=1)
    (e,) = rec.events
    assert (e.mode, e.fill_x, e.fill_y) == ("self", X, 37.6)


def test_new_phases_have_a_colour_and_a_label():
    from src.analysis import viz_style
    for ph in (P.STEP_OUT, P.STEP_BACK):
        assert ph in viz_style._PICKER_COLOR and ph in viz_style._PICKER_LABEL
    assert len(set(viz_style._PICKER_COLOR.values())) == len(viz_style._PICKER_COLOR)   # 色は重ならない
