"""収穫順の是正（畝沿い serpentine）の単体・回帰テスト。

layout.harvest_order（畝群→蛇行）と、assignment 経由で sim_rt の seq が「横薙ぎ」でなく「畝沿い」
になることを固定する。旧バグ（_plan の (y,x) グローバルソート＝横薙ぎ）への回帰防止。
"""
from __future__ import annotations

from src.config import load_setup, load_training_specs
from src.config.conditions import build_conditions
from src.domain.layout import harvest_order
from src.domain.models.vine import Vine
from src.sim_rt import runner
from src.sim_rt.policy import get_policy


def _v(x: float, y: float) -> Vine:
    return Vine(x, y, ())          # 果房は順序に無関係なので空でよい


# ---- layout.harvest_order（純関数） ----

def test_serpentine_alternates_direction_per_column() -> None:
    """列0(x=0)=下→上、列1(x=4)=上→下、列2(x=8)=下→上（boustrophedon）。入力順は不問（x でグルーピング）。"""
    vines = (
        _v(8.0, 3.0), _v(0.0, 6.0), _v(4.0, 0.0), _v(0.0, 0.0), _v(8.0, 0.0),
        _v(4.0, 3.0), _v(0.0, 3.0), _v(8.0, 6.0), _v(4.0, 6.0),
    )
    order = [(v.x, v.y) for v in harvest_order(vines)]
    assert order == [
        (0.0, 0.0), (0.0, 3.0), (0.0, 6.0),     # 列0 下→上
        (4.0, 6.0), (4.0, 3.0), (4.0, 0.0),     # 列1 上→下
        (8.0, 0.0), (8.0, 3.0), (8.0, 6.0),     # 列2 下→上
    ]


def test_column_grouped_not_cross_row() -> None:
    """列を出し切ってから次の列（横薙ぎでない）。"""
    vines = (_v(0.0, 5.0), _v(4.0, 0.0), _v(0.0, 0.0), _v(4.0, 5.0))
    xs = [v.x for v in harvest_order(vines)]
    assert xs == [0.0, 0.0, 4.0, 4.0]


def test_single_column_is_bottom_up() -> None:
    vines = (_v(0.0, 6.0), _v(0.0, 0.0), _v(0.0, 3.0))
    assert [v.y for v in harvest_order(vines)] == [0.0, 3.0, 6.0]


def test_two_faces_same_lane_not_interleaved() -> None:
    """VSP 両面(x=中心±δ)は別列＝面ごとに出し切る（y で交互にしない）。"""
    vines = (_v(0.8, 0.0), _v(1.2, 0.0), _v(0.8, 3.0), _v(1.2, 3.0))
    xs = [v.x for v in harvest_order(vines)]
    assert xs == [0.8, 0.8, 1.2, 1.2]          # 面- を出し切ってから面+


def test_empty() -> None:
    assert harvest_order(()) == ()


# ---- sim_rt 経由の回帰（収穫順が方式非依存に直る） ----

def _seq(training: str, cond_name: str = "C1", picker: int = 0) -> list[tuple[float, float]]:
    setup = load_setup("exp004")
    tspecs = load_training_specs("exp004")
    cond = build_conditions(setup, tspecs, training)[cond_name]
    w = runner.build_world(cond, setup, u=0.0, seed=0)
    return [(b.x, b.y) for b in w.pickers[picker].seq]


def test_seq_is_along_row_not_cross_row() -> None:
    """seq は畝沿いの serpentine（畝境界で y 進行が反転・x は畝内で一定）＝横薙ぎ(x が毎歩変わる)でない。

    収穫順是正後は下降畝も滑らか（樹間の鋸歯なし・doc??）なので「大きな y 戻り回数」では判定できない。
    serpentine の本質＝(1) y 進行方向の反転が 1 回以上、(2) x が変わるのは畝境界だけ（横薙ぎなら毎歩変わる）。
    """
    seq = _seq("overhead")
    dirs = [1 if b[1] > a[1] else -1 for a, b in zip(seq, seq[1:]) if abs(b[1] - a[1]) > 1e-6]
    reversals = sum(1 for a, b in zip(dirs, dirs[1:]) if a != b)
    assert reversals >= 1                                   # 畝境界で蛇行＝畝沿い
    x_transitions = sum(1 for a, b in zip(seq, seq[1:]) if a[0] != b[0])
    assert x_transitions < len(seq) // 10                  # x は畝内で長く一定（横薙ぎなら毎歩変わる）


def test_vsp_travel_drops_after_order_fix() -> None:
    """vsp は収穫順の是正だけで picker_travel が激減（旧 53,374m → ~4,654m）。"""
    setup = load_setup("exp004")
    tspecs = load_training_specs("exp004")
    cond = build_conditions(setup, tspecs, "vsp")["C1"]
    m = runner.run_condition(cond, setup, get_policy("fifo"), 0.5, 1e7, u=0.0, seed=0)
    assert m.picker_travel_m < 10_000
