"""実行カーネル: run / step / done だけ（tick の DES カーネル・複数エージェント）。

遷移は agents、配車は policy、時間は clock、座標は kinematics に分離。engine は「動かす→時間を進める」のみ。
"""
from __future__ import annotations

from ..domain.ports import PhysicsParams
from . import agents
from . import depot                              # cea10: 拠点を動かす
from . import traffic                            # cea15 F9: すれ違いと混雑
from .clock import Clock
from .kinematics import EPS
from .policy import Policy
from .state import P, R, World


def step(w: World, phys: PhysicsParams, policy: Policy, t: float, dt: float) -> None:
    """1 tick: （拠点を動かす判断・cea10→）全ピッカー→配車→全ロボの順に状態を進める（時刻 t は予測型の早出し判定に使う）。

    固定休憩（doc06/02 §12）は **picker 側だけ**が持つ（step_picker が work-based deferred で管理）。
    ロボは休憩概念なし＝通常運転（休憩中の作業者がいても要求があれば配車・回収・depot 帰還）。
    """
    w.tick_end = t + dt                          # cea07: この tick の終わりの時刻（畝の箱の記録の時刻。cea09 の追従 F2 の配車が、刻みを出すのにも使う。cea10 の拠点の開閉の時刻にも使う）
    w.tick_start = t                             # cea16-2: この tick の頭の時刻（人が空くまでの見込みが読む）
    if w.traffic is not None:
        traffic.begin_tick(w, dt)                # cea15 F9: tick の頭（待つ順・拠点の場所・詰まりの見張り）
    depot.step(w, phys, t)                       # cea10: 拠点を動かす判断（隅に固定の世界では何もしない）
    for pid in range(len(w.pickers)):
        agents.step_picker(w, pid, phys, t, dt)  # 満杯なら requests へ積む
    policy.dispatch(w, phys, t)                  # idle ロボ→担当（reactive=要求／予測=満杯予測で早出し）
    for rid in range(len(w.robots)):
        agents.step_robot(w, rid, phys, dt)


def done(w: World) -> bool:
    """全ピッカー完了・要求なし・畝に箱なし（cea07）・全ロボが担当なしで在荷ゼロ（RETURNING の空帰還は終了を妨げない・doc29）。"""
    return (
        all(p.phase is P.DONE for p in w.pickers)
        and not w.requests
        and not w.ground                         # cea07: 畝に箱が残っている間は終わらない（置き運用でなければ常に空）
        and all(r.serving is None and r.busy_s <= EPS and r.carrying_kg <= EPS for r in w.robots)
    )


def stalled(w: World) -> bool:
    """混雑の本体が、詰まりの印を立てたか（cea15 F9 の (m3)）。混雑なしの世界は、いつも偽。"""
    return w.traffic is not None and w.traffic.stalled


def run(w: World, phys: PhysicsParams, policy: Policy, clock: Clock, max_t: float, recorder=None) -> None:
    """終了 or max_t まで step を回す。時刻は Clock 一元管理。

    recorder!=None なら **毎 tick の実状態を記録**する（capture は World を読むだけ＝副作用なし）。
    recorder=None（既定）は従来と同一＝metrics 経路に一切影響しない（recorder なしと byte 一致）。
    cea15 F9: 混雑の本体が詰まりの印を立てたら、そこで打ち切る（stalled）。
    """
    if recorder is not None:
        recorder.capture(w, clock.t)               # t=0 の初期状態
    while not done(w) and clock.t < max_t and not stalled(w):
        step(w, phys, policy, clock.t, clock.dt)
        clock.tick()
        if recorder is not None:
            recorder.capture(w, clock.t)           # step 後の実状態
