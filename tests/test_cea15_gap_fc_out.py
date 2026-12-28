"""(h10) 出ると決めた台の通り方は、相手が満杯になった後も、だれにも頼んでいない間は、その枕地への「待つ」と「道を空けて
もらう」を毎 tick 比べて、小さい方（書き手 fc。期待は全部、文からの手計算）。

置き方（幅 0.60・全長 0.80 m・畝間 2.0・台 0.5 m/s = 1 tick 0.25 m・歩き 0.395 m/tick。横の範囲 0.80 ÷ 2 + 0.5 = 0.90 m）:
台 0 = (4, 12.0)。y 0 へ「待つ」で出ると決めてある。すれ違えない相手の台はいない。向かい合う 2 人（縦の差 1.8 m 以下）は、
0.9 + 0.6 + 0.9 = 2.4 > 2.0 で通れず、1 人の横は 0.9 + 0.6 + 0.3 = 1.8 で通れる。
- 人 2（右 4.8）: 4.0 で 600 s 摘む。
- 人 3（左 3.2）: 4.0 で 5 s 摘んで、担当を終える。(h9)「担当の房を摘み終えた人は、摘み終えた時」→ 人 2 との組は 5 s で解ける。台が
  組の範囲の始まり 4.9 に着くのは (12 − 4.9) ÷ 0.5 = 14.2 s 後なので、「待つ」は失う時間が 0。「頼む」は、人が歩く分だけ大きい
  → 初めは「待つ」。11 tick 目からは、道に通れない組が無い。
- 人 4（左 3.2）: 21 tick 目の頭に 3.6 へ来て、600 s 摘む（それまでは、いない）。人 2 との組が解けるのは約 600 s 後 →
  「待つ」= 約 600 s、「頼む」= 数 s なので、頼むへ替わる。
頼む相手と所: 人 4 なら 4.0 − 1.8 − 0.05 = 2.15（歩く 1.45 m）、人 2 なら 3.6 − 1.85 = 1.75（歩く 2.25 m）→ 近い人 4 に 2.15。
頼む時: (h6)「向かい合う 2 人の時の、横の範囲に着くまでは、組のうち、先に着く方の横の範囲」= 人 2 の 4.0 + 0.9 = 4.9。そこへ着くまでの
秒 ≤ 歩く 1.45 ÷ 0.79 + 1.0 = 2.84 s → 台が 4.9 + 0.5 × 2.84 = 6.32 以下。n tick 目の初めの台は 12 − 0.25 × (n − 1) なので、
初めて当たるのは n = 24（6.25）。人 4 は次の tick から 4 tick（1.45 ÷ 0.395 = 3.7）で、28 tick 目に着く。台が 4.9 を切るのは
29 tick 目（4.75）なので、台は 1 度も止まらない: 12 ÷ 0.25 = 48 tick で y 0。
相手（人 1）は満杯で待っている。
- 同じ通路の時: 左 3.2 の 30.0。引き返す道は、20.0 で向かい合って交換の途中（あと 500 s。頼めない）の人 5・人 6 がふさぎ、500 s 以上。出て、
  奥から、受け渡しの手前 31.2 まで入り直すのは (12 + 4 + 40 + 8.8) ÷ 0.5 = 129.6 s → 出続ける（比べるのは 1 回だけ）。
- 別の通路の時: 右隣の通路の 7.2・29.0。比べずに出続ける。
"""
from __future__ import annotations

import pytest

from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R
from src.sim_rt.traffic import decide
from tests import _world15 as W

Row = tuple[float, float, dict[int, float]]      # 台 0 の y・人 4 の y・台 0 が頼んでいる人と行く先


def _run(other_aisle: bool, n: int) -> list[Row]:
    phys = W.phys_fix(1, (0.60, 0.80))
    w = W.lane_world(phys, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 12.0))
    if other_aisle:
        W.place(w, 1, (7.2, 29.0), 0.0, P.WAITING)
    else:
        W.place(w, 1, (3.2, 30.0), 0.0, P.WAITING)
        for q, x in ((5, 3.2), (6, 4.8)):
            W.place(w, q, (x, 20.0), phase=P.EXCHANGING)
            w.pickers[q].busy_s = 500.0
    W.walker(w, 2, 4.8, [4.0], 600 * W.RATE, 0.0)
    W.walker(w, 3, 3.2, [4.0], 5 * W.RATE, 0.0)
    r = w.robots[0]
    r.serving, r.phase, r.goal = 1, R.TO_PICKUP, w.pickers[1].pos
    tr = w.traffic
    assert tr is not None and tr.rules.band(0) == pytest.approx(0.9)
    decide.commit(tr, 0, "spot", ("held", 0.0, "wait", 1))
    out: list[Row] = []
    for t in range(1, n + 1):
        if t == 21:
            W.walker(w, 4, 3.2, [3.6], 600 * W.RATE, 0.0)
        traffic.begin_tick(w, 0.5)
        for p in (2, 3, 4):
            agents.step_picker(w, p, phys, (t - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        out.append((r.pos[1], w.pickers[4].pos[1], dict(tr.asking.get(0) or {})))
    return out


@pytest.mark.parametrize("other_aisle", [False, True], ids=["same aisle", "another aisle"])
def test_h10_way_out_turns_to_asking_after_the_partner_is_full(other_aisle: bool) -> None:
    """23 tick 目まで、だれにも頼まない（21 tick 目に、人 4 が来て、組ができる）。24 tick 目に、人 4 だけに 2.15 へ頼み、28 tick 目に
    人 4 が着く。台は、毎 tick 0.25 m 下り、48 tick 目に y 0（出る枕地は替わらない）。"""
    rows = _run(other_aisle, 48)
    assert not any(r[2] for r in rows[:23])
    assert rows[23][2] == {4: pytest.approx(2.15)}
    assert rows[27][1] == pytest.approx(2.15)
    assert [r[0] for r in rows] == [pytest.approx(12.0 - 0.25 * t) for t in range(1, 49)]
