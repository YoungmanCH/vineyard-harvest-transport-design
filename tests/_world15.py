"""15-4（すれ違いと混雑）の、場面のテストの助け。実装の中身に寄らない。

使うのは、土台の関数（runner・agents・engine・metrics・設定の読み方）と、混雑の差し込み口（r15/plumb/API.md の
begin_tick・drive・handed・stats）だけ。`w.traffic` の中身は読まない・書かない。
約束（実装の側に求める事）:
- 台の位置を書き換えるのは、枕地の上（y = 0 か y = H）だけ。通路の中の初めの位置は、空の通路へ、枕地の入口から
  走らせて作る（enter）。だから、実装は、枕地の上の台について、位置のほかに覚えを持たない事。
- 人は、位置・相・房の並び・箱の中身を、tick の間に書き換えて置く（place・walker）。
回し方: 実装の作業フォルダで `PYTHONPATH=. <python> -m pytest <このフォルダ>/test_cea15_scenes.py`。
"""
from __future__ import annotations

from collections.abc import Callable

import pytest

from run_cea15_traffic import block_setup
from src.config.loader import load_setup, load_training_specs
from src.config.schema import CrateSize, TrafficBlock, TrafficParams, VehicleBody
from src.domain.condition import Condition
from src.domain.models.bunch import Bunch
from src.domain.models.field import Coordinate, Field
from src.domain.ports import PhysicsParams
from src.experiment.kappa_sweep import tree_setup
from src.sim_rt import agents, engine, runner, traffic
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import get_policy
from src.sim_rt.state import GroundCrate, P, R, World

EXP = "cea15_traffic"
GATE, GROUND = "predictive_adaptive_reject", "ground_oldest"
RATE = 3.5 * 20.0 / 3600.0                      # kg/s 摘む速さ（3.5 箱/h × 20 kg = 70 kg/h）
WALK = 0.79                                     # m/s 人の歩く速さ（1 tick に 0.395 m）
STANDARD3 = (1.192, 1.128)                      # テスト用の機体（全幅・全長）。横の範囲 1.128 ÷ 2 + 0.5 = 1.064
W132 = (1.32, 2.023)                            # 実験の機体 w132。横の範囲 2.023 ÷ 2 + 0.5 = 1.5115
NAMES = ["vehicle_width_m", "vehicle_length_m", "one_lane", "aisle_wait_s", "n_aisle_waits",
         "person_wait_s", "n_person_waits", "vehicle_wait_s", "n_vehicle_waits", "depot_wait_s",
         "n_depot_waits", "n_yield", "yield_per_picker_s", "person_block_per_picker_s",
         "n_person_blocks", "n_step_back", "make_way_per_picker_s", "n_forced", "n_forced_crate",
         "n_detour", "n_retreat", "n_retreat_served", "n_drop_shift", "drop_shift_m",
         "n_drop_nowhere", "max_in_segment", "stalled"]


def phys_fix(kappa: int, size: tuple[float, float]) -> PhysicsParams:
    """全幅・全長 size の機体（その場で回る）・積載 kappa・20 kg の箱の物理。ほかの値は setup.yaml の common。"""
    s = load_setup(EXP)
    c = s.passing.crates["kg20"]
    params = TrafficParams(vehicle=VehicleBody(width=size[0], length=size[1], turn="in_place"),
                           crate=CrateSize(length=c.length, width=c.width, height=c.height),
                           **dict(s.passing.common))
    base = tree_setup(s, "adjacent", s.base_speed, 0.1, kappa)
    return base.model_copy(update={"traffic": params})


def phys_real(body: str, crate: str) -> PhysicsParams:
    """実験の機体 body・箱 crate の物理（かたまりの設定と同じ: 1 箱の量・摘む速さ・積載・混雑の設定）。"""
    s = load_setup(EXP)
    block = TrafficBlock(body=body, crate=crate, trainings=s.trainings, methods=s.methods)
    t = block_setup(s, block)
    (kappa,) = t.kappa.levels
    return tree_setup(t, "adjacent", t.base_speed, 0.1, kappa)


def phys_plain(kappa: int) -> PhysicsParams:
    """混雑を書かない物理（土台と同じ動き）。"""
    s = load_setup(EXP)
    return tree_setup(s, "adjacent", s.base_speed, 0.1, kappa).model_copy(update={"traffic": None})


def cond(training: str, n: int = 8, r: int = 2, field: Field | None = None) -> Condition:
    spec = load_training_specs(EXP)[training]
    area = field or Field(W=60.0, H=40.0)
    return Condition(name="t", scale="t", field=area, N=n, R=r, training=spec)


def build(phys: PhysicsParams, training: str, r: int = 2, n: int = 8) -> World:
    """60 × 40 m の垣根の世界（ばらつき 0・種 0・割当 adjacent）。人は、担当の畝の頭にいる。"""
    return runner.build_world(cond(training, n, r), phys, u=0.0, seed=0, harvest_mode="adjacent")


def lane_world(phys: PhysicsParams, training: str = "vsp_r25", r: int = 2) -> World:
    """60 × 40 m の垣根。人はみな奥の枕地の上 (40, 40) に置き（どの通路にも入らない）、台 0 は人 0 へ向かう。
    台はみな拠点 (0, 0)。試す人・箱は、place・crate で置く。畝間 2.5 m の通路 2 は中心 x = 5.0・面 3.95 と 6.05、
    2.0 m は中心 4.0・面 3.2 と 4.8。台 0 は、相手 0 へ向かう相（TO_PICKUP）。"""
    w = build(phys, training, r)
    for p in w.pickers:
        p.pos, p.phase, p.seq, p.i = (40.0, 40.0), P.PICKING, (), 0
    w.robots[0].serving, w.robots[0].phase = 0, R.TO_PICKUP   # 本物の配車は、相手と TO_PICKUP を一緒に入れる
    return w


def place(w: World, pid: int, pos: Coordinate, kg: float = 100.0, phase: P = P.PICKING) -> None:
    """人 pid を pos に置き、今の房に kg 残す（摘み終えるまで動かない）。摘む速さは RATE。"""
    p = w.pickers[pid]
    p.pos, p.phase, p.pick_left, p.seq, p.i, p.rate_kg_s = pos, phase, kg, (), 0, RATE


def walker(w: World, pid: int, x: float, ys: list[float], kg: float, crate_kg: float,
           phase: P = P.PICKING) -> None:
    """人 pid を、面 x の房 ys（1 房 kg）の先頭に置く。PICKING なら先頭の房を摘み始めた所、MOVING なら
    今の位置から先頭の房へ歩く所（位置は、呼んだ後に書き換える）。箱の中身は crate_kg。"""
    p = w.pickers[pid]
    p.seq = tuple(Bunch(x, y, kg) for y in ys)
    p.i, p.pos, p.phase, p.crate_kg, p.rate_kg_s = 0, (x, ys[0]), phase, crate_kg, RATE
    p.pick_left = kg if phase is P.PICKING else 0.0


def crate(cid: int, pos: Coordinate, pid: int = 7) -> GroundCrate:
    """pos に置かれた 20 kg の箱（置いた人 pid・置いた時刻 0 s）。"""
    return GroundCrate(cid, pid, pos, 20.0, 0.0)


def tick(w: World, rid: int = 0, target: Coordinate | None = None, step: float = 0.5,
         stop: float = 2.0) -> bool:
    """1 tick（0.5 s）: 台 rid を target（既定は人 0）へ step [m] 進める。着いたかを返す。"""
    traffic.begin_tick(w, 0.5)
    goal = w.pickers[0].pos if target is None else target
    w.robots[rid].pos, arrived = traffic.drive(w, rid, goal, step, stop=stop)
    return arrived


def tick_with(w: World, phys: PhysicsParams, pids: list[int], n: int, rid: int = 0,
              target: Coordinate | None = None, step: float = 0.25, stop: float = 2.0) -> bool:
    """n 番めの tick を engine.step と同じ順で: 人 pids（よける・道を空ける・戻る・待つ）→ 台 rid を step [m]。"""
    traffic.begin_tick(w, 0.5)
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
    goal = w.pickers[0].pos if target is None else target
    w.robots[rid].pos, arrived = traffic.drive(w, rid, goal, step, stop=stop)
    return arrived


def people_tick(w: World, phys: PhysicsParams, pids: list[int], n: int) -> None:
    """n 番めの tick に、人 pids だけを動かす（台は止まったまま）。"""
    traffic.begin_tick(w, 0.5)
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)


def enter(w: World, rid: int, pos: Coordinate, far: bool = False) -> None:
    """台 rid を、通路の中の pos に置く。手前（far なら奥）の枕地の入口に置き、空の通路を、0.5 m ずつ pos まで
    走らせる（通った道で、いる通路と進んだ向きが決まる）。人・箱を置く前に呼ぶ。"""
    r = w.robots[rid]
    keep = (r.serving, r.phase, r.goal)          # 置く間は、用事を外す（相手へ向かう台として走らせない）
    r.serving, r.phase, r.goal = None, R.IDLE, None
    r.pos = (pos[0], w.field.H if far else 0.0)
    for _ in range(400):
        traffic.begin_tick(w, 0.5)
        r.pos, arrived = traffic.drive(w, rid, pos, 0.5, stop=0.0)
        if arrived:
            break
    assert at(r.pos, pos[0], pos[1]), f"台を {pos} に置けない: {r.pos}"
    r.serving, r.phase, r.goal = keep


def at(pos: Coordinate, x: float, y: float) -> bool:
    """位置が (x, y) か（歩みを足した丸めを許す）。"""
    return pos == pytest.approx((x, y), abs=1e-6)


def visited(pts: list[Coordinate], x: float, y: float) -> bool:
    return any(at(q, x, y) for q in pts)


def beside(pts: list[Coordinate], y: float, band: float, cx: float, height: float = 40.0) -> bool:
    """通路（中心 cx）の中で、y の横の範囲（band）に入った位置があるか。"""
    return any(abs(q[0] - cx) <= 1e-6 and 0.0 < q[1] < height and abs(q[1] - y) <= band
               for q in pts)


def stats(w: World) -> traffic.TrafficStats:
    st = traffic.stats(w)
    assert st is not None
    return st


def run_small(training: str, method: str, phys: PhysicsParams, r: int, n: int = 4, dt: float = 0.5,
              probe: Callable[[World, float], None] | None = None, limit: float = 400000.0
              ) -> tuple[World, Metrics, float]:
    """小さい圃場（30 × 40 m・n 人・ばらつき 0.1・種 0）を終わりまで回す。probe は毎 tick の見張り。"""
    pol = get_policy(method)
    c0 = cond(training, n=n, r=r, field=Field(W=30.0, H=40.0))
    w = runner.build_world(c0, phys, u=0.1, seed=0, harvest_mode="adjacent")
    traffic.check_policy(w, pol)
    c, erec = Clock(dt=dt), CrateEventRecorder()
    erec.capture(w, c.t)
    while not engine.done(w) and c.t < limit and not (w.traffic is not None and w.traffic.stalled):
        engine.step(w, phys, pol, c.t, c.dt)
        c.tick()
        erec.capture(w, c.t)
        if probe is not None:
            probe(w, c.t)
    erec.finalize(w, c.t)
    return w, metrics(w, c, erec.events), c.t
