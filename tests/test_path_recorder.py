"""PathRecorder（実走行経路の厳密記録）の TDD。

frame 点群を直線で結ぶと stride 間引きで角が斜めに化ける。本記録器は実際に通った頂点だけを軸並行
ポリラインとして残す（追跡する移動目標も階段で残す）。実走行でも metrics は不変（読むだけ）。
"""
from __future__ import annotations

from src.config import load_setup, load_training_specs
from src.config.conditions import build_conditions
from src.sim_rt import runner
from src.sim_rt.path_recorder import PathRecorder, _Track
from src.sim_rt.policy import get_policy
from src.sim_rt.state import P, R


def _axis_parallel(pts) -> bool:
    return all(a[0] == b[0] or a[1] == b[1] for a, b in zip(pts, pts[1:]))


def test_track_compresses_collinear_run():
    """同軸の直進は中間点を圧縮し端点だけ残す（頂点 = 向きが変わる点）。"""
    t = _Track()
    for y in (0.0, 1.0, 2.0, 3.0):
        t.push((5.0, y), R.TO_DEPOT, 60.0, 2.0)
    assert [p for p, _ in t.verts] == [(5.0, 0.0), (5.0, 3.0)]


def test_track_keeps_corner_and_is_axis_parallel():
    """L 字（上って横）は角を 1 つ残し、全セグメント軸並行。"""
    t = _Track()
    for pt in [(1.0, 0.0), (1.0, 3.0), (5.0, 3.0)]:
        t.push(pt, R.TO_PICKUP, 60.0, 2.0)
    pts = [p for p, _ in t.verts]
    assert pts == [(1.0, 0.0), (1.0, 3.0), (5.0, 3.0)]
    assert _axis_parallel(pts)


def test_track_expands_dual_axis_tick_into_corner():
    """1 tick で両座標が動いた入力も field_path で角に展開＝斜めを残さない（同一畝内）。"""
    t = _Track()
    t.push((1.0, 2.0), P.MOVING, 60.0, 2.0)
    t.push((1.4, 2.4), P.MOVING, 60.0, 2.0)               # 両座標変化（微小な角またぎ）
    pts = [p for p, _ in t.verts]
    assert _axis_parallel(pts) and len(pts) >= 3


def test_track_breaks_run_on_phase_change():
    """同軸の直進でも相が変われば頂点を割る（色分けの境界を保つ）。"""
    t = _Track()
    t.push((5.0, 0.0), R.TO_PICKUP, 60.0, 2.0)
    t.push((5.0, 3.0), R.TO_PICKUP, 60.0, 2.0)
    t.push((5.0, 5.0), R.TO_DEPOT, 60.0, 2.0)
    assert [ph for _, ph in t.verts] == [R.TO_PICKUP, R.TO_PICKUP, R.TO_DEPOT]


def test_track_captures_pursuit_staircase():
    """移動目標を追う階段は全段を残す（両端の field_path 復元では L に潰れる＝Tier2 の必要性）。"""
    from src.analysis.rt.detail import _lane_polyline
    t = _Track()
    path = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 2.0), (2.0, 2.0)]
    for pt in path:
        t.push(pt, R.TO_PICKUP, 60.0, 2.0)
    assert [p for p, _ in t.verts] == path                # 全段の角を保持（1 本に潰れない）
    xs, ys = _lane_polyline([path[0], path[-1]], lane_pitch=2.0, height=60.0)
    assert list(zip(xs, ys)) != path                      # 両端だけの復元は実経路と一致しない


def _cond(training: str = "overhead", name: str = "C1"):
    setup = load_setup("exp004")
    ts = load_training_specs("exp004")
    return build_conditions(setup, ts, training)[name], setup


def test_record_detail_tracks_axis_parallel_and_metric_invariant():
    """実走行で記録された全 track は軸並行（斜めゼロ）かつ metrics は不変（読むだけ＝コア不変）。"""
    cond, setup = _cond()
    m_plain = runner.run_condition(cond, setup, get_policy("predictive"), 0.5, 1e7, u=0.0, seed=0)
    m, tr, _, _ = runner.record_detail(cond, setup, get_policy("predictive"), 0.5, 1e7, frame_stride=50, u=0.0, seed=0)
    assert m == m_plain
    assert tr.picker_tracks and tr.robot_tracks
    for t in tr.picker_tracks:
        assert _axis_parallel(t)
    for t in tr.robot_tracks:
        assert _axis_parallel([p for p, _ in t])
