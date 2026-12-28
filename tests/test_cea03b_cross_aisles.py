"""cea03b（畝を途中で区切る横断用の通路）: 道・果房・設定と、動かして確かめる 3 つ。

計画は CEA/experiments/projects/03b-cross-aisles/plan.md。通路は lane の値（LanePitch.aisles）に載せるので、
ロボットと人の動き・配車・見積りのコードは cea03 のまま（道の関数だけが変わる）。
"""
from __future__ import annotations

import math
import pickle
import random

import pytest

from src.config.conditions import build_conditions
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import Cea02Setup, KappaReportSpec
from src.domain import geometry, layout
from src.domain.condition import Condition
from src.domain.geometry import LanePitch, vehicle_lanes
from src.domain.models.field import Field
from src.domain.training import get_topology, lane_pitch_of
from src.sim_rt import agents, engine
from src.sim_rt import kinematics as kin
from src.sim_rt.clock import Clock
from src.sim_rt.policy import Nearest
from src.sim_rt.state import P, PickerRT, Request, RobotRT, World
from tests.test_cea02_milkrun import _phys, _run_real

EXP = "cea03b_cross_aisles"
H = 100.0
ROW = LanePitch(4.0, "row", aisles=(50.0,))                 # 横切れない棚。畝幅 4 m・通路 y = 50
VSP = LanePitch(2.5, "aisle", wall=0.2, aisles=(50.0,))     # 垣根。畝幅 2.5 m・面は樹冠の線 ± 0.2 m・通路 y = 50
SMALL = Field(W=30.0, H=40.0, aisles=(20.0,), aisle_width=2.0)   # テスト用の小さな圃場（畝の真ん中に通路）


# ===== 通路の位置と設定 =====
def test_aisle_positions():
    assert geometry.aisle_positions(100.0, 50.0) == (50.0,)
    assert geometry.aisle_positions(200.0, 50.0) == (50.0, 100.0, 150.0)
    assert geometry.aisle_positions(40.0, 50.0) == ()         # 畝が短い（区画 1 つ）→ 通路なし
    assert geometry.aisle_positions(100.0, None) == ()


def test_setup_is_cea03_with_one_aisle_in_m3():
    s, ref = load_setup(EXP), load_setup("cea03_milkrun_sweep")
    assert isinstance(s, Cea02Setup)
    for part in ("robot", "picker", "crate", "dispatch", "breaks", "rt", "kappa"):
        assert getattr(s, part) == getattr(ref, part)          # 物理・方式の設定・反復・台数と積載の軸は 03 と同じ
    assert (s.u_levels, s.harvest_modes, s.methods, s.trainings) == (
        ref.u_levels, ref.harvest_modes, ref.methods, ref.trainings)
    m3 = next(c for c in ref.conditions if c.name == "M3")
    assert [c.model_dump(exclude={"scale", "aisle_spacing", "aisle_width"}) for c in s.conditions] == [
        m3.model_dump(exclude={"scale", "aisle_spacing", "aisle_width"})]
    assert (s.conditions[0].aisle_spacing, s.conditions[0].aisle_width) == (50.0, 2.0)
    assert all(c.aisle_spacing is None and c.aisle_width == 0.0 for c in ref.conditions)   # 03 は通路なし
    n = (len(s.conditions) * len(s.kappa.robots) * len(s.kappa.levels) * len(s.trainings)
         * len(s.methods) * s.rt.n_reps)
    assert n == 270                                            # 1 × 3 × 3 × 3 × 2 × 5


def test_report_has_the_columns_of_cea03():
    rep, ref = load_report(EXP, KappaReportSpec), load_report("cea03_milkrun_sweep", KappaReportSpec)
    assert rep.columns == ref.columns and rep.figures == ref.figures       # 03 の結果と同じ列・同じ図で並べる
    assert not {"rho_kappa", "mu_r_kappa", "t_tour_s"} & set(rep.columns.runs + rep.columns.cells)   # 式の列は出さない
    assert [(c.field, c.method) for c in rep.viz_cells] == [("M3R1", "predictive_adaptive_reject")]
    assert rep.viz_kappas == [5]                               # 動画は仕立て 3 × 積載 5 箱の 3 本


def test_aisles_reach_the_field_and_the_lanes():
    tr = load_training_specs(EXP)
    conds = build_conditions(load_setup(EXP), tr, "vsp")
    assert (conds["M3"].field.aisles, conds["M3"].field.aisle_width) == ((50.0,), 2.0)
    for name in ("overhead", "overhead_nocross", "vsp"):
        cond = build_conditions(load_setup(EXP), tr, name)["M3"]
        assert lane_pitch_of(cond).aisles == (50.0,)
        assert vehicle_lanes(lane_pitch_of(cond)).aisles == (50.0,)       # ロボットの道も同じ通路
    from src.experiment.kappa_sweep import grid_setup
    from src.experiment.runner import expand_by_training
    s = load_setup(EXP)
    grid = expand_by_training(grid_setup(s), tr, s.trainings)       # 掃引が回す条件（台数 3 × 仕立て 3）
    assert sorted({c.name for c in grid}) == ["M3R1", "M3R2", "M3R3"] and len(grid) == 9
    assert all(c.field.aisles == (50.0,) and c.field.aisle_width == 2.0 for c in grid)
    old = build_conditions(load_setup("cea03_milkrun_sweep"), load_training_specs("cea03_milkrun_sweep"), "vsp")
    assert all(c.field.aisles == () and c.field.aisle_width == 0.0 for c in old.values())
    assert all(lane_pitch_of(c).aisles == () for c in old.values())


def test_lane_pitch_keeps_its_aisles():
    assert vehicle_lanes(VSP).aisles == (50.0,) and vehicle_lanes(VSP).center
    back = pickle.loads(pickle.dumps(VSP))
    assert (float(back), back.kind, back.wall, back.center, back.aisles) == (2.5, "aisle", 0.2, False, (50.0,))
    assert LanePitch(4.0, "row").aisles == ()                 # 書かなければ通路なし
    for bad in ((0.0,), (60.0, 50.0), (50.0, 50.0)):
        with pytest.raises(ValueError):
            LanePitch(4.0, "row", aisles=bad)


# ===== 道: 横切れない棚（row） =====
def test_row_lanes_cross_at_the_aisle():
    a, b = (2.0, 30.0), (14.0, 70.0)                         # 3 畝離れた 2 点。通路 y = 50 をはさむ
    assert geometry.field_distance(a, b, H, ROW) == pytest.approx(20.0 + 12.0 + 20.0)        # 通路で渡る: 52
    assert geometry.field_path(a, b, H, ROW) == (a, (2.0, 50.0), (14.0, 50.0), b)
    assert geometry.field_distance(a, b, H, LanePitch(4.0, "row")) == pytest.approx(112.0)   # 通路なし: 枕地を回る
    a, b = (2.0, 25.0), (14.0, 25.0)                         # 手前の枕地と通路が同じ長さ（50）→ y の小さい枕地
    assert geometry.field_distance(a, b, H, ROW) == pytest.approx(25.0 + 12.0 + 25.0)
    assert geometry.field_path(a, b, H, ROW) == (a, (2.0, 0.0), (14.0, 0.0), b)
    a, b = (1.0, 10.0), (1.5, 50.0)                          # 同じ畝の帯の中は、通路に関係なく直行
    assert geometry.field_distance(a, b, H, ROW) == pytest.approx(40.5)


# ===== 道: 垣根（aisle） =====
def test_people_cross_the_canopy_only_on_a_crossing_line():
    a, b = (3.95, 30.0), (6.45, 70.0)                        # 隣の通路の面どうし（樹冠の線 x = 6.25 をはさむ）
    assert geometry.field_distance(a, b, H, VSP) == pytest.approx(20.0 + 2.5 + 20.0)         # 通路 y = 50 で渡る
    assert geometry.field_path(a, b, H, VSP) == (a, (3.95, 50.0), (6.45, 50.0), b)
    on_line = (6.25, 50.0)                                   # 通路の線の上で、樹冠の線の x にいる人
    assert geometry.field_path(on_line, b, H, VSP) == (on_line, (6.45, 50.0), b)             # 面へ出てから畝に沿う
    assert geometry.field_distance(on_line, b, H, VSP) == pytest.approx(0.2 + 20.0)


def test_robots_run_on_aisle_centres_and_cross_on_the_line():
    v = vehicle_lanes(VSP)
    r, p = (2.5, 30.0), (6.45, 70.0)                         # ロボットは通路 1 の中心。相手は通路 3 の面
    assert geometry.field_path(r, p, H, v) == (r, (2.5, 50.0), (7.5, 50.0), (7.5, 70.0), p)
    assert geometry.field_distance(r, p, H, v) == pytest.approx(20.0 + 5.0 + 20.0 + 1.05)
    r = (6.0, 50.0)                                          # 通路の線の上を渡っている途中のロボット
    assert geometry.field_path(r, p, H, v) == (r, (7.5, 50.0), (7.5, 70.0), p)
    assert geometry.field_distance(r, p, H, v) == pytest.approx(1.5 + 20.0 + 1.05)
    plain = vehicle_lanes(LanePitch(2.5, "aisle", wall=0.2))  # 通路なし: 手前の枕地を回る（同じ長さなら y = 0）
    assert geometry.field_distance((2.5, 30.0), p, H, plain) == pytest.approx(30.0 + 5.0 + 70.0 + 1.05)


# ===== 道: 乱数の点で、道がありえない所を通らないことを確かめる =====
def _canopy_lines(lp: LanePitch, width: float) -> list[float]:
    return [(r + 0.5) * lp for r in range(int(width // lp))]


def _check_path(path, lp: LanePitch, h: float, width: float, vehicle: bool) -> list[str]:
    """道の 1 区間ずつを見て、ありえない動きを文字で返す（空なら問題なし）。"""
    lines, bad = (0.0, *lp.aisles, h), []
    on_line = lambda y: any(abs(y - c) <= 1e-9 for c in lines)
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        if x1 != x2 and y1 != y2:
            bad.append(f"斜めに動いた {(x1, y1)} {(x2, y2)}")
        if y1 == y2 and x1 != x2 and not on_line(y1):          # 畝の途中で横に動く
            lo, hi = min(x1, x2), max(x1, x2)
            walls = _canopy_lines(lp, width) if lp.kind == "aisle" else [k * lp for k in range(1, int(width // lp))]
            if any(lo < wx < hi for wx in walls):
                bad.append(f"横断線でない所で壁を越えた y={y1} x={x1}→{x2}")
        if x1 == x2 and y1 != y2 and lp.kind == "aisle":       # 畝に沿って動く
            if geometry.in_canopy(x1, lp):
                bad.append(f"樹冠の中を畝に沿って動いた x={x1}")
            if vehicle and abs(x1 / lp - round(x1 / lp)) > 1e-9:
                bad.append(f"ロボットが通路の中心でない所を畝に沿って走った x={x1}")
    return bad


def _random_points(rng: random.Random, lp: LanePitch, h: float, width: float, n: int):
    """人が立ちうる点: 畝の中（棚は畝の中心、垣根は面）か、横断線の上。"""
    m, pts = int(width // lp), []
    for _ in range(n):
        if rng.random() < 0.3:                                 # 横断線の上（x は自由）
            pts.append((rng.uniform(0.0, width), rng.choice((0.0, *lp.aisles, h))))
        elif lp.kind == "aisle":                               # 垣根の面
            pts.append(((rng.randrange(m) + 0.5) * lp + rng.choice((-1, 1)) * lp.wall, rng.uniform(0.0, h)))
        else:                                                  # 棚の畝の中心
            pts.append(((rng.randrange(m) + 0.5) * lp, rng.uniform(0.0, h)))
    return pts


def test_the_path_check_finds_impossible_moves():
    """下の検査（_check_path）が、ありえない動きを実際に見つけることを先に確かめる。"""
    through = geometry.field_path((2.0, 30.0), (14.0, 70.0), H, ROW)      # 通路 y = 50 で渡る道
    assert _check_path(through, ROW, H, 40.0, vehicle=False) == []
    assert _check_path(through, LanePitch(4.0, "row"), H, 40.0, vehicle=False) != []   # 通路の無い圃場なら壁越え
    through = geometry.field_path((3.95, 30.0), (6.45, 70.0), H, VSP)
    assert _check_path(through, VSP, H, 40.0, vehicle=False) == []
    assert _check_path(through, LanePitch(2.5, "aisle", wall=0.2), H, 40.0, vehicle=False) != []
    assert _check_path(((6.25, 10.0), (6.25, 20.0)), VSP, H, 40.0, vehicle=False) != []          # 樹冠の中を畝に沿う
    assert _check_path(((6.45, 10.0), (6.45, 20.0)), vehicle_lanes(VSP), H, 40.0, vehicle=True) != []   # 面を走るロボット
    assert _check_path(((2.0, 10.0), (6.0, 20.0)), ROW, H, 40.0, vehicle=False) != []            # 斜め


@pytest.mark.parametrize("lp", [ROW, VSP, LanePitch(4.0, "row", aisles=(25.0, 50.0, 75.0)),
                                LanePitch(2.5, "aisle", wall=0.2, aisles=(25.0, 50.0, 75.0))],
                         ids=["row-1", "vsp-1", "row-3", "vsp-3"])
def test_paths_never_pass_where_they_cannot(lp):
    rng, width = random.Random(0), 40.0
    people = _random_points(rng, lp, H, width, 400)
    for a, b in zip(people, people[1:]):
        path = geometry.field_path(a, b, H, lp)                # 人の道
        assert _check_path(path, lp, H, width, vehicle=False) == []
        assert geometry.field_distance(a, b, H, lp) == pytest.approx(
            sum(abs(p[0] - q[0]) + abs(p[1] - q[1]) for p, q in zip(path, path[1:])))
        direct = abs(a[0] - b[0]) + abs(a[1] - b[1])
        assert geometry.field_distance(a, b, H, lp) >= direct - 1e-9                 # 直線より短くはならない
        assert geometry.field_distance(a, b, H, lp) <= geometry.field_distance(      # 通路があって遠くはならない
            a, b, H, LanePitch(float(lp), lp.kind, lp.wall)) + 1e-9
    if lp.kind == "aisle":                                     # ロボットの道（始点は通路の中心か横断線の上）
        v, m = vehicle_lanes(lp), int(width // lp)
        for b in people:
            a = ((rng.uniform(0.0, width), rng.choice((0.0, *lp.aisles, H))) if rng.random() < 0.3
                 else (rng.randrange(1, m) * lp, rng.uniform(0.0, H)))
            path = geometry.field_path(a, b, H, v)
            assert _check_path(path[:-1], v, H, width, vehicle=True) == []            # 最後の 1 区間は人へ寄る横の動き
            assert _check_path(path, v, H, width, vehicle=False) == []
            assert geometry.field_distance(a, b, H, v) == pytest.approx(
                sum(abs(p[0] - q[0]) + abs(p[1] - q[1]) for p, q in zip(path, path[1:])))


@pytest.mark.parametrize("lp", [ROW, VSP, LanePitch(4.0, "row", aisles=(25.0, 50.0, 75.0)),
                                LanePitch(2.5, "aisle", wall=0.2, aisles=(25.0, 50.0, 75.0))],
                         ids=["row-1", "vsp-1", "row-3", "vsp-3"])
def test_stepping_along_the_path_keeps_the_route_and_the_length(lp):
    """毎 tick、今いる点から道を引き直して進んでも（kinematics.advance）、残りの道のりは進んだ分だけ減り、
    進んだ道のりの合計（agents と同じ測り方）は初めの距離と同じで、ありえない所を通らない。"""
    rng, width, m = random.Random(1), 40.0, int(40.0 // lp)
    people = _random_points(rng, lp, H, width, 120)
    runs = [(a, b, lp, 0.395, False) for a, b in zip(people, people[1:])]            # 人: 0.79 m/s × 0.5 s
    if lp.kind == "aisle":                                    # ロボット: 0.5 m/s × 0.5 s。始点は通路の中心か横断線の上
        v = vehicle_lanes(lp)
        for b in people:
            a = ((rng.uniform(0.0, width), rng.choice((0.0, *lp.aisles, H))) if rng.random() < 0.3
                 else (rng.randrange(1, m) * lp, rng.uniform(0.0, H)))
            runs.append((a, b, v, 0.25, True))
    else:
        runs += [(a, b, lp, 0.25, False) for a, b in zip(people, people[1:])]        # 棚のロボットは人と同じ道
    for a, b, lanes, step, vehicle in runs:
        total = geometry.field_distance(a, b, H, lanes)
        pos, moved, arrived, n = a, 0.0, False, 0
        while not arrived:
            new, arrived = kin.advance(pos, b, H, step, lanes)
            assert _check_path(geometry.field_path(pos, new, H, lanes), lanes, H, width, vehicle) == []
            moved += geometry.field_distance(pos, new, H, lanes)
            assert geometry.field_distance(new, b, H, lanes) == pytest.approx(total - moved, abs=1e-6)
            pos, n = new, n + 1
            assert n <= total / step + 2                       # 進まない tick が無い
        assert moved == pytest.approx(total, abs=1e-6)


# ===== 果房: 通路の帯には実らせない =====
def _planting(training: str, field: Field):
    cond = Condition(name="t", scale="t", field=field, N=2, R=1, training=load_training_specs(EXP)[training])
    return layout.build_planting(cond, get_topology(cond.training.topology).vine_lines(cond))


def test_no_bunches_in_the_aisle_band():
    assert layout.aisle_bands((50.0,), 2.0) == ((49.0, 51.0),)
    assert layout.aisle_bands((), 2.0) == () and layout.aisle_bands((50.0,), 0.0) == ()
    with_aisle = Field(W=100.0, H=100.0, aisles=(50.0,), aisle_width=2.0)
    for training in ("overhead", "overhead_nocross", "vsp"):
        ys = [b.y for v in _planting(training, with_aisle).vines for b in v.bunches]
        assert ys and not any(49.0 < y < 51.0 for y in ys)
    # 棚: 1 畝は 33 株 × 38 房 = 1,254 房（1 株の房は 3 m に 38 個 = 約 7.9 cm ごと）。帯にかかるのは、真ん中の株
    # （y = 50）の 26 房: 株の中心からの距離 |(j + 0.5) / 38 − 0.5| × 3 < 1 → j = 6 … 31
    base = _planting("overhead", Field(W=100.0, H=100.0))
    cut = _planting("overhead", with_aisle)
    n0, n1 = sum(len(v.bunches) for v in base.vines), sum(len(v.bunches) for v in cut.vines)
    rows = len(base.lane_xs)
    assert (n0, n0 - n1) == (rows * 33 * 38, rows * 26)
    assert len(cut.vines) == len(base.vines)                  # 真ん中の株は 12 房が残るので、株は減らない


def test_planting_is_unchanged_without_an_aisle_or_without_a_width():
    for training in ("overhead", "vsp"):
        base = _planting(training, Field(W=100.0, H=100.0))
        assert _planting(training, Field(W=100.0, H=100.0, aisles=(50.0,), aisle_width=0.0)) == base
        assert _planting(training, Field(W=100.0, H=100.0, aisles=(), aisle_width=2.0)) == base


# ===== 動かして確かめる 2: 足し算との一致（通路で渡る 1 巡回） =====
@pytest.mark.parametrize("lanes,total", [(ROW, 344.0), (LanePitch(4.0, "row"), 464.0)], ids=["aisle", "no-aisle"])
def test_one_tour_through_the_aisle_matches_the_sum(lanes, total):
    """拠点 → (2, 60) の人 → 隣の畝の (6, 60) の人 → 拠点。0.5 m/s・交換 10 s・1 箱 10 s で降ろす。

    通路あり: 走る 62 + (10 + 4 + 10) + 66 = 152 m → 304 s。交換 20 s、降ろす 20 s → 344 s。
    通路なし: 2 人目へは奥の枕地を回る（40 + 4 + 40 = 84 m）→ 走る 212 m → 424 s。足して 464 s。
    """
    pickers = tuple(PickerRT(pos=pos, seq=(), crate_kg=10.0, phase=P.WAITING) for pos in ((2.0, 60.0), (6.0, 60.0)))
    w = World(field=Field(10.0, H), box_kg=10.0, pickers=pickers, robots=(RobotRT(pos=(0.0, 0.0)),),
              lane_pitch=lanes)
    for i, p in enumerate(pickers):
        w.requests.append(Request(i, p.pos))
    phys = _phys(2, speed=0.5)
    phys.robot.exchange_time, phys.robot.unload_time, phys.robot.unload_time_per_crate = 10.0, 0.0, 10.0
    c = Clock(dt=0.5)
    while not engine.done(w) and c.t < 1e6:
        engine.step(w, phys, Nearest(), c.t, c.dt)
        c.tick()
    assert w.robots[0].n_tours == 1 and w.robots[0].n_served == 2
    assert total - 1e-6 <= c.t <= total + 0.5 + 1e-6           # 終わりは tick の終わり（最大 0.5 s）


# ===== 動かして確かめる 1・3: 刻みの一致と、毎 tick の見張り（小さな圃場・通路 y = 20・積載 3 箱） =====
# 垣根は、平均の待ちの基準を 2.0 s にしている（横切れない棚は 02・03 と同じ 0.5 s）。実装の後に回すと、垣根は
# 8.48 s（刻み 0.5 s）と 9.93 s（0.05 s）で 1.44 s 違った（箱数と完了時間は基準の内）。時間の刻み 0.5 s は固定なので、
# 原因は調べず、限界として result.md に書く（ユーザー判断 2026-12-18）。
@pytest.mark.parametrize("training,wait_tol", [("overhead_nocross", 0.5), ("vsp", 2.0)])
def test_dt05_matches_dt005_with_an_aisle(training, wait_tol):
    _, a = _run_real(training, "predictive_adaptive_reject", 3, 0.5, exp=EXP, field=SMALL)
    _, b = _run_real(training, "predictive_adaptive_reject", 3, 0.05, exp=EXP, field=SMALL)
    assert a.total_crates == b.total_crates
    assert abs(a.makespan_s - b.makespan_s) <= 1e-3 * b.makespan_s
    assert abs(a.mean_wait_s - b.mean_wait_s) <= max(wait_tol, 0.02 * b.mean_wait_s)


@pytest.mark.parametrize("training", ["overhead_nocross", "vsp"])
def test_no_impossible_moves_with_an_aisle(training, monkeypatch):
    """通路のある圃場で、壁（垣根は樹冠の線、棚は畝の帯の境目）を越えるのは横断線の近くだけ。ロボットは通路を使う。"""
    rw = 30.0 / math.floor(30.0 / load_training_specs(EXP)[training].row_spacing)
    h, vsp, lines = SMALL.H, training == "vsp", (0.0, 20.0, 40.0)
    side = (lambda x: math.floor(x / rw - 0.5)) if vsp else (lambda x: math.floor(x / rw))
    far = lambda y: min(abs(y - c) for c in lines) > 1.0      # どの横断線からも 1 m より離れている
    off = lambda x: abs(x / rw - (0.0 if vsp else 0.5) - round(x / rw - (0.0 if vsp else 0.5))) > 1e-6
    #   ↑ ロボットが畝に沿って走る線（垣根は通路の中心 k·rw、棚は畝の中心 (k+0.5)·rw）から外れている
    bad, prev, crossing, n_ex = [], [], [0], [0]
    orig = agents._pickup

    def pickup(w, rid, phys, budget):
        r = w.robots[rid]
        pid, before = r.serving, r.n_served
        used = orig(w, rid, phys, budget)
        if r.n_served > before:
            n_ex[0] += 1
            p = w.pickers[pid]
            if vsp and round(r.pos[0] / rw) != round(p.pos[0] / rw):
                bad.append(f"樹冠越しの受け渡し {r.pos} {p.pos}")
            if abs(p.pos[1] - 20.0) < 1.0:
                bad.append(f"通路の帯の中で箱が満杯になった {p.pos}")
        return used

    monkeypatch.setattr(agents, "_pickup", pickup)

    def probe(w):
        now = [p.pos for p in w.pickers] + [r.pos for r in w.robots]
        for a, b in zip(prev, now):
            if far(a[1]) and far(b[1]) and side(a[0]) != side(b[0]):
                bad.append(f"横断線から離れた所で壁を越えた {a} {b}")
        prev[:] = now
        for r in w.robots:
            if r.bin_count > 3:
                bad.append(f"荷台が積載を超えた {r.bin_count}")
            if r.pos[1] == 20.0 and off(r.pos[0]):
                crossing[0] += 1                               # 通路の線の上を横に渡っている途中
            elif vsp and 0.0 < r.pos[1] < h and r.pos[1] != 20.0 and off(r.pos[0]):
                bad.append(f"ロボットが、横断線でない所で通路の中心を外れた {r.pos}")

    w, m = _run_real(training, "predictive_adaptive_reject", 3, 0.5, probe=probe, exp=EXP, field=SMALL)
    assert bad == [] and n_ex[0] > 0
    assert crossing[0] > 0                                     # ロボットが通路の線の上を実際に横に渡った
    assert w.delivered_kg == pytest.approx(sum(p.carried_kg for p in w.pickers))
    assert m.n_crates_eff == m.total_crates
