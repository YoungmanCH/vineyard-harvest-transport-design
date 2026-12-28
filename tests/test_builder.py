"""build_state（フロー 1・構築）: 条件から正しい世界を組み立てるか。"""
from src.sim.builder import build_state
from tests._world import CONDITIONS, SPEC


def test_build_state_shape_and_initial_status():
    cond = CONDITIONS["C1"]
    s = build_state(cond, SPEC)

    assert len(s.plots) == cond.N
    assert len(s.pickers) == cond.N
    assert len(s.capacity) == cond.N
    assert len(s.robots) == cond.R

    assert all(c > 0 for c in s.capacity)
    assert all(p.status == "harvesting" for p in s.pickers)
    assert all(r.status == "waiting_at_depot" for r in s.robots)
    assert all(r.pos == cond.field.depot for r in s.robots)   # robot は集荷拠点から開始


def test_build_state_run_state_starts_empty():
    s = build_state(CONDITIONS["C1"], SPEC)
    assert all(not p.reserved and not p.requested and p.crates_done == 0 and p.request_time == 0.0
               for p in s.pickers)
    assert all(r.dest is None and r.free_at == 0.0 for r in s.robots)
