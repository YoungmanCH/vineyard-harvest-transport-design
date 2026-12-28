"""exp007: 動的・最寄りフリー畝の収穫（設計書 projects/exp007/01）の TDD。

- units.build_units: overhead=畝／vsp=面 の単位分割（純関数・被覆）。
- UnitBoard.claim_nearest: 最寄りの空き単位を1つ払い出す（取得後は返らない・空は None）。
- 動的 e2e: マス保存（全単位が収穫される）・static は board=None で従来経路（byte 一致の要）。
"""

from src.config import load_setup, load_training_specs
from src.experiment.runner import expand_by_training
from src.domain import layout, theory
from src.domain.models.field import Field
from src.domain.training import get_topology
from src.domain.units import HarvestUnit, build_units
from src.sim_rt import runner
from src.sim_rt.policy import get_policy
from src.sim_rt.state import UnitBoard


def _c1(topology: str):
    """exp007 の C1（小条件）を指定 topology で作る（planting/units の被覆・e2e に使う）。"""
    ts = load_training_specs("exp007")
    setup = load_setup("exp007")
    return [c for c in expand_by_training(setup, ts, [topology]) if c.name == "C1"][0], setup


def _planting(cond):
    return layout.build_planting(cond, get_topology(cond.training.topology).vine_lines(cond))


# ---------- T1/T2: build_units 被覆・面分割 ----------
def test_units_overhead_one_per_bed():
    """overhead: 単位数 = 畝数 M・face は 0 のみ・全樹を過不足なく被覆。"""
    cond, _ = _c1("overhead")
    planting = _planting(cond)
    units = build_units(planting, cond)
    from src.domain import geometry
    m_rows, _rw = geometry.row_grid(cond.field.W, cond.training.row_spacing)
    assert len(units) == m_rows
    assert {u.key[1] for u in units} == {0}                       # overhead は face=0 のみ
    covered = sum(len(u.bunches) for u in units)
    assert covered == len(planting.bunches)                       # 全果房を被覆（非重複・端数なし）


def test_units_vsp_one_per_face():
    """vsp: 単位数 = 2M（畝×2面）・face∈{0,1}・全樹を被覆。"""
    cond, _ = _c1("vsp")
    planting = _planting(cond)
    units = build_units(planting, cond)
    from src.domain import geometry
    m_rows, _rw = geometry.row_grid(cond.field.W, cond.training.row_spacing)
    assert len(units) == 2 * m_rows
    assert {u.key[1] for u in units} == {0, 1}                    # 両面
    covered = sum(len(u.bunches) for u in units)
    assert covered == len(planting.bunches)


# ---------- T3/T4: claim_nearest 最寄り・取得・決定性 ----------
def test_claim_nearest_picks_closest_and_consumes():
    """pos から最寄りの空き単位を返し、取得後は taken=True で二度と返らない。空なら None。"""
    field = Field(10.0, 10.0, depot=(0.0, 0.0))
    units = (
        HarvestUnit(key=(0, 0), bunches=(), near=(1.0, 1.0), far=(1.0, 9.0)),  # depot に近い
        HarvestUnit(key=(1, 0), bunches=(), near=(9.0, 1.0), far=(9.0, 9.0)),  # 遠い
    )
    board = UnitBoard(units=units, taken=[False, False])
    first, rev1 = board.claim_nearest((0.0, 0.0), field, lane_pitch=1.0)
    assert first.key == (0, 0) and rev1 is False                  # 近い方・近端(near)入場
    second, _ = board.claim_nearest((0.0, 0.0), field, lane_pitch=1.0)
    assert second.key == (1, 0)                                   # 残り（取得済みは返らない）
    assert board.claim_nearest((0.0, 0.0), field, lane_pitch=1.0) is None   # 空


def test_claim_nearest_enters_from_far_end_when_closer():
    """遠端 far が近ければ reversed=True（逆向き収穫＝戻り歩行を避ける蛇行）。"""
    field = Field(10.0, 10.0, depot=(0.0, 0.0))
    unit = HarvestUnit(key=(0, 0), bunches=(), near=(1.0, 0.0), far=(1.0, 10.0))
    board = UnitBoard(units=(unit,), taken=[False])
    _u, rev = board.claim_nearest((1.0, 10.0), field, lane_pitch=1.0)   # far 端の直上に居る
    assert rev is True                                                  # 遠端から入る＝反転


# ---------- T5: 動的 e2e マス保存 ----------
def test_dynamic_conserves_mass_overhead():
    """dynamic は全単位を収穫＝Σdelivered_kg が圃場総収量に一致（取り残しなし）。"""
    cond, setup = _c1("overhead")
    m = runner.run_condition(cond, setup, get_policy("fifo"), setup.rt.dt, setup.rt.max_time,
                             u=0.0, seed=0, harvest_mode="adjacent")
    total_yield = sum(theory.plot_yields(cond))
    assert m.delivered_kg == __import__("pytest").approx(total_yield, rel=1e-9)
    assert m.makespan_s > 0.0                                     # 停止性（有限 makespan）


def test_dynamic_conserves_mass_vsp():
    cond, setup = _c1("vsp")
    m = runner.run_condition(cond, setup, get_policy("fifo"), setup.rt.dt, setup.rt.max_time,
                             u=0.0, seed=0, harvest_mode="adjacent")
    total_yield = sum(theory.plot_yields(cond))
    assert m.delivered_kg == __import__("pytest").approx(total_yield, rel=1e-9)


# ---------- T8: zone は board=None（従来経路）----------
def test_zone_build_world_has_no_board():
    """harvest_mode='zone'（既定）は board=None＝adjacent フックを通らない（従来と byte 一致の要）。"""
    cond, setup = _c1("overhead")
    w_default = runner.build_world(cond, setup, u=0.0, seed=0)                       # 既定
    w_zone = runner.build_world(cond, setup, u=0.0, seed=0, harvest_mode="zone")
    w_adj = runner.build_world(cond, setup, u=0.0, seed=0, harvest_mode="adjacent")
    assert w_default.board is None and w_zone.board is None                          # 既定=zone
    assert w_adj.board is not None                                                   # adjacent のみ台帳を持つ
    # 既定と明示 zone は同一の担当（seq 長）＝現挙動一致
    assert [len(p.seq) for p in w_default.pickers] == [len(p.seq) for p in w_zone.pickers]


# ---------- T10: schema ----------
def test_exp007_setup_loads():
    """load_setup('exp007') が通り harvest_mode と u_levels（yaml 設定）を持つ。"""
    setup = load_setup("exp007")
    assert setup.harvest_mode == "adjacent"
    assert setup.u_levels and setup.u_levels[0] == 0.0        # yaml の u_levels が読める（u ばらつきを yaml で設定・1個でも可）


# ---------- 設計02: u_levels（yaml 設定）----------
def test_u_levels_rejects_negative():
    """u_levels は非負のみ（負の CV は fail-fast）。1個設定も可。"""
    import pytest
    from src.config.schema import Exp007Setup
    base = dict(
        robot={"exchange_time": 10, "unload_time": 10, "initial_status": "waiting_at_depot"},
        robot_speed_levels=[0.5],                              # 速度の単一ソース（設計 projects/exp007/04 §B）
        picker={"harvest_rate": 3.5, "walk_speed_mean": 0.79, "walk_speed_cv": 0, "self_unload_time": 10},
        crate={"capacity": 20}, dispatch={"wait_aware_dwell_weight": 1.0},
        breaks={"enabled": False, "work_block": 1, "break_dur": 1}, methods=["fifo"], harvest_mode="adjacent",
        conditions=[{"name": "C", "scale": "s", "width": 40, "length": 40, "pickers": 3, "robots": 1}])
    Exp007Setup(**base, u_levels=[0.1])                        # 1個だけも OK
    Exp007Setup(**base, u_levels=[0.0, 0.1])                   # 複数も OK
    with pytest.raises(Exception):
        Exp007Setup(**base, u_levels=[0.0, -0.1])             # 負値は拒否


def test_u_setup_overrides_and_degenerates_at_zero():
    """u_setup: rt.u を掃引値に上書き。u=0 は n_reps=1（決定論）・u>0 は元 n_reps。元 setup は不変。"""
    from src.experiment.runner import u_setup
    setup = load_setup("exp007")
    orig_n = setup.rt.n_reps                                  # 元の反復数（setup.yaml 由来＝単一ソース。値を固定して不変性を検証）
    s0 = u_setup(setup, 0.0)
    s1 = u_setup(setup, 0.15)
    assert s0.rt.u == 0.0 and s0.rt.n_reps == 1               # u=0 → 決定論 1 試行
    assert s1.rt.u == 0.15 and s1.rt.n_reps == orig_n         # u>0 → 元の反復数
    assert setup.rt.u == 0.0 and setup.rt.n_reps == orig_n    # 元は不変（model_copy）
