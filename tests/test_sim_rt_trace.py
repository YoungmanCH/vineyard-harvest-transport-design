"""sim_rt 記録（FrameRecorder / record_condition）の忠実性・副作用なしを固定する。"""
from __future__ import annotations

from src.config import load_setup, load_training_specs
from src.config.conditions import build_conditions
from src.sim_rt import runner
from src.sim_rt.policy import get_policy
from src.sim_rt.recorder import _snap


def _cond_setup():
    setup = load_setup("exp004")
    tspecs = load_training_specs("exp004")
    conds = build_conditions(setup, tspecs, setup.trainings[0])
    return conds["C1"], setup


def test_recording_is_side_effect_free():
    """記録は World を読むだけ＝metrics は recorder なしと完全一致（record_trace=False で byte 一致）。"""
    cond, setup = _cond_setup()
    m_plain = runner.run_condition(cond, setup, get_policy("fifo"), 0.5, 1e7, u=0.0, seed=0)
    m_rec, _ = runner.record_condition(cond, setup, get_policy("fifo"), 0.5, 1e7, stride=10, u=0.0, seed=0)
    assert m_rec == m_plain


def test_snap_copies_world_verbatim():
    """_snap は実状態（pos/phase）をそのまま写す（推定・補間しない）。"""
    cond, setup = _cond_setup()
    w = runner.build_world(cond, setup, u=0.0, seed=0)
    fr = _snap(w, 12.5)
    assert fr.t == 12.5
    assert fr.pickers[0].pos == w.pickers[0].pos
    assert fr.pickers[0].phase is w.pickers[0].phase
    assert fr.robots[0].pos == w.robots[0].pos


def test_frames_start_at_zero_and_increase():
    """フレーム時刻は t=0 始まり・狭義単調増加（tick 実時刻）。"""
    cond, setup = _cond_setup()
    _, tr = runner.record_condition(cond, setup, get_policy("fifo"), 0.5, 1e7, stride=50, u=0.0, seed=0)
    ts = [f.t for f in tr.frames]
    assert ts[0] == 0.0
    assert all(b > a for a, b in zip(ts, ts[1:]))


def test_progress_monotonic_and_consumes_all():
    """各 picker の消費数 i は単調非減少・終端は全果房消費＝残果房 seq[i:] が空（sim 進捗駆動）。

    finalize が終端フレームを保証するので stride>1 でも終端＝完了状態（gif が完了で終わる）。
    """
    import math
    from collections import Counter
    cond, setup = _cond_setup()
    _, tr = runner.record_condition(cond, setup, get_policy("fifo"), 0.5, 1e7, stride=50, u=0.0, seed=0)
    for pid in range(tr.n_pickers):                 # 旧 len(tr.seqs)（設計00 D3/D15）
        consumed = [f.pickers[pid].i for f in tr.frames]
        assert consumed == sorted(consumed)         # 戻らない（収穫は不可逆）
    # 終端で全果房消費（完走）＝消費イベントの座標多重集合が全果房（all_bunches 派生）と一致・すべて finite
    assert all(math.isfinite(e.t) for e in tr.harvest_events)
    assert Counter((e.x, e.y) for e in tr.harvest_events) == Counter(tr.all_bunches)


def test_stride_decimates():
    """stride は表示フレームを間引く（各フレームは実 tick）。フレーム数 ≈ 全 tick / stride。"""
    cond, setup = _cond_setup()
    _, a = runner.record_condition(cond, setup, get_policy("fifo"), 0.5, 1e7, stride=1, u=0.0, seed=0)
    _, b = runner.record_condition(cond, setup, get_policy("fifo"), 0.5, 1e7, stride=10, u=0.0, seed=0)
    assert len(b.frames) <= len(a.frames)
    assert abs(len(b.frames) - round(len(a.frames) / 10)) <= 2


def test_window_bounds_frames():
    """window=[t0,t1] のフレームは全て窓内の実時刻。"""
    cond, setup = _cond_setup()
    _, tr = runner.record_condition(cond, setup, get_policy("fifo"), 0.5, 1e7,
                                    stride=1, window=(100.0, 200.0), u=0.0, seed=0)
    assert tr.frames and all(100.0 <= f.t <= 200.0 for f in tr.frames)


def test_frames_match_independent_resim():
    """記録フレーム == 独立に tick 単位で回した sim の実状態（補間ゼロ・エイリアシング無し＝そのまま投影）。

    『模擬でなく実状態をそのまま投影』の決定的検証。stride=1 の各フレームが、別個に build_world→step を
    回した世界の pos/phase/i と完全一致する。CAP で短く打ち切り（部分一致でも tick 単位の同一性は証明できる）。
    """
    from src.sim_rt import engine
    from src.sim_rt.clock import Clock

    setup = load_setup("exp004")
    tspecs = load_training_specs("exp004")
    cond = build_conditions(setup, tspecs, "vsp")["C1"]   # 垣根（両面＝動きが複雑）
    CAP = 1500.0

    _, tr = runner.record_condition(cond, setup, get_policy("fifo"), 0.5, CAP, stride=1, u=0.0, seed=0)

    w = runner.build_world(cond, setup, u=0.0, seed=0)
    clock = Clock(dt=0.5)
    pol = get_policy("fifo")
    ref = [([p.pos for p in w.pickers], [p.phase for p in w.pickers],
            [r.pos for r in w.robots], [p.i for p in w.pickers])]
    while not engine.done(w) and clock.t < CAP:
        engine.step(w, setup, pol, clock.t, clock.dt)
        clock.tick()
        ref.append(([p.pos for p in w.pickers], [p.phase for p in w.pickers],
                    [r.pos for r in w.robots], [p.i for p in w.pickers]))

    frames = tr.frames[:len(ref)]                       # finalize 終端は照合外
    assert len(frames) == len(ref)
    for fr, (pp, pph, rp, pi) in zip(frames, ref):
        assert [s.pos for s in fr.pickers] == pp
        assert [s.phase for s in fr.pickers] == pph
        assert [s.pos for s in fr.robots] == rp
        assert [s.i for s in fr.pickers] == pi
    # 実軌跡である（静止画／全フレーム同一位置でない）
    assert len({tuple(s.pos for s in fr.pickers) for fr in frames}) > 1
