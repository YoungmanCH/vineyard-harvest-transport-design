"""4 つの直しの場面のテスト: (p4) 何人にも頼んだ時の頼みの終わり・(h10) 出ると決めた事の終わり・(w4) 受け渡しの始まり。
（(h10) の待つ入口は test_cea15_gap_09.py に在る。）

期待値は、計画書 §2 の要件の文と寸法からの手計算（docstring の式）。コードを動かして出た値は写していない。
どちらも、畝間 2.0 m の通路 2（中心 x = 4.0・面 3.2 と 4.8）・台 1 台（0.5 m/s。1 tick 0.25 m）・人 0.79 m/s
（1 tick 0.395 m）・1 tick 0.5 s。tick の中では、人が先、台が後に動く。
w038 = 0.38 × 0.53 m（横の範囲 0.765 m）、w060 = 0.60 × 0.89 m（0.945 m）。
"""
from __future__ import annotations

import pytest

from tests import _world15 as W
from src.domain.ports import PhysicsParams
from src.sim_rt import agents, traffic
from src.sim_rt.state import P, R, World
from src.sim_rt.traffic import decide


def _step(w: World, phys: PhysicsParams, pids: range, n: int) -> None:
    """n 番めの tick: 人 pids → 台 0。"""
    traffic.begin_tick(w, 0.5)
    for pid in pids:
        agents.step_picker(w, pid, phys, (n - 1) * 0.5, 0.5)
    agents.step_robot(w, 0, phys, 0.5)


@pytest.mark.parametrize("body, gap, to, ask1, ask3, done, back", [
    ("w038", 1.2, 12.78, 9, 12, 17, 29),
    ("w060", 1.6, 13.54, 7, 11, 16, 42),
])
def test_p4_two_asked_people_are_both_released_when_both_have_walked(
        body: str, gap: float, to: float, ask1: int, ask3: int, done: int, back: int) -> None:
    """(p4)「頼みは終わる（何人に頼んでいても、みな歩き終えて、組が無くなった時に、みな終わる…）」「その後、その人は、
    乗り物が、残った人の横を通り過ぎるまで、着いた所で待つ」「(h3) で 1 回よけてから、戻る」。
    台 (4, 5) から奥の (3.2, 34) で待つ相手へ: tick n の終わりに y = 5 + 0.25 n。人 1 (3.2, 10)・人 2 (4.8, 10)・
    人 3 (3.2, 10 + g)・人 4 (4.8, 10 + g)。b = 横の範囲。g ≤ 2b なので、人 1 と 4、人 2 と 3 も通れない組。
    - 歩く先: 残る人から 2b + 0.05 先。10 + 2b + 0.05 は人 4 と組になるので、その先 → 人 1・3 とも
      10 + g + 2b + 0.05 = 12.78（w038）・13.54（w060）。同じ条件の 2 人は、番号の若い人 → 人 1、次に人 3。
    - 人 1 に頼む tick（(h6): 範囲の始まり 10 − b まで ≤ 歩く + 1.0 s）: w038 は歩く 2.78 ÷ 0.79 = 3.519 s →
      y ≥ 9.235 − 2.259 = 6.976 → tick の初めが 7.0 の 9。w060 は 3.54 ÷ 0.79 = 4.481 s → y ≥ 9.055 − 2.741 =
      6.314 → 6.5 の 7。歩くのは次の tick から。
    - 人 3 に頼む tick: 人 2・3 も、初めから通れない組（g ≤ 2b）なので、人 1 が離れるのを待たずに、その組の時で頼む
      （一覧 63）。組の先に着く方は人 2 なので、始まりは同じ 10 − b。w038 は y ≥ 9.235 − 0.5 × (1.58 ÷ 0.79 + 1) =
      7.735 → tick の初めが 7.75 の 12。w060 は y ≥ 9.055 − 0.5 × (1.94 ÷ 0.79 + 1) = 7.327 → 7.5 の 11。
    - 着く tick: w038 は人 1 が 2.78 ÷ 0.395 → 8 歩 = 17、人 3 が 1.58 ÷ 0.395 = 4 歩 = 16（人 3 だけが着いた tick:
      頼みは 2 人とも残る）。w060 は人 1 が 3.54 ÷ 0.395 → 9 歩 = 16、人 3 が 1.94 ÷ 0.395 → 5 歩 = 16。
      → 頼みは w038 が 17、w060 が 16 tick 目に、2 人とも終わる。その時の台は 9.25・9.0 で、着いた 2 人の横にはまだ来ていない。
    - 戻り始め w038（よけが起きない: 0.75 + 0.5 + 0.38 + 0.3 = 1.93 ≤ 2.0）: 残った人 4 の横を過ぎる
      5 + 0.25 n > 11.2 + 0.765 = 11.965 → n = 28 の終わり（12.0）→ 29 tick 目から。
    - 戻り始め w060（1.85 + 0.3 = 2.15 > 2.0 で、よける）: 着いた 2 人の横に入る 5 + 0.25 n > 13.54 − 0.945 = 12.595 →
      31 tick 目（12.75。人 4 の横 12.545 も過ぎた）。よける 5 s = 10 tick（32〜41）→ 42 tick 目から。
    - 台は、1 度も止まらない。人 2・4 は動かない。道を空けた 2 回。よけた回数は w038 が 0、w060 が 4（1 人 1 回）。"""
    phys = W.phys_real(body, "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, tr = w.robots[0], w.traffic
    assert tr is not None
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 5.0))
    W.place(w, 0, (3.2, 34.0), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    home = {1: 10.0, 2: 10.0, 3: 10.0 + gap, 4: 10.0 + gap}
    for pid, y in home.items():
        W.walker(w, pid, 3.2 if pid % 2 else 4.8, [y], 6000.0 * W.RATE, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 34.0)
    for n in range(1, 56):
        _step(w, phys, range(5), n)
        assert W.at(r.pos, 4.0, 5.0 + 0.25 * n), (n, r.pos)
        want = {}
        if ask1 <= n < done:
            want[1] = to
        if ask3 <= n < done:
            want[3] = to
        assert tr.asking.get(0, {}) == pytest.approx(want), (n, tr.asking.get(0))
        for pid, asked in ((1, ask1), (3, ask3)):
            y = min(home[pid] + 0.395 * max(n - asked, 0), to)
            if n >= back:
                y = max(to - 0.395 * (n - back + 1), home[pid])
            assert w.pickers[pid].pos == pytest.approx((3.2, y), abs=1e-6), (n, pid)
        for pid in (2, 4):
            assert W.at(w.pickers[pid].pos, 4.8, home[pid]), (n, pid)
    st = W.stats(w)
    assert (st.n_step_back, st.n_yield, st.n_forced) == (2, 0 if body == "w038" else 4, 0)
    assert (st.person_wait_s, st.n_person_waits) == (0.0, 0)


def _leaving_world() -> tuple[World, PhysicsParams]:
    """幅 0.38 m・積載 2 箱。台 (4, 5.5)。相手（人 0）は (3.2, 5.0) で摘み、次の房は 5.5、満杯まで 7.75 s。
    人 1 (3.2, 6.6)・人 2 (4.8, 6.6) は長く摘む（間を通れない: 0.9 + 0.38 + 0.9 = 2.18 > 2.0）。"""
    phys = W.phys_fix(2, (0.38, 0.53))
    w = W.lane_world(phys, "vsp_r20", r=1)
    r = w.robots[0]
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 5.5))
    W.walker(w, 0, 3.2, [5.0, 5.5], 6000.0 * W.RATE, w.box_kg - 7.75 * W.RATE)
    W.walker(w, 1, 3.2, [6.6, 7.1], 6000.0 * W.RATE, 0.0)
    W.walker(w, 2, 4.8, [6.6, 7.1], 6000.0 * W.RATE, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 5.0)
    return w, phys


def test_h10_decision_to_leave_ends_when_the_partner_fills_on_the_way_out() -> None:
    """(h10)「出ると決めたら、枕地へ出るまで選び直さない（…その前に、相手が満杯で待ち始めたら、出ると決めた事は
    そこで終わり、受け渡しの距離まで寄る）」。覚えは手で置かない（(h10) の比べで、自然に出ると決まる）。
    置き方は _leaving_world。台 5.5 は、相手がこれから摘む範囲 5.0〜5.5 の横 = 相手の先の側。横の範囲 0.765。
    見込み = max(満杯まで 7.75 s, 道のり ÷ 0.5 + 台が失う) + 人が失う:
    - ③ 手前の枕地へ出て、同じ入口から相手の後ろ 5.0 − 0.815 = 4.185 へ: (5.5 + 4.185) ÷ 0.5 = 19.37 s。相手 1 人の
      横は動かずに通れる（0.75 + 0.5 + 0.38 + 0.3 = 1.93 ≤ 2.0）ので、失う時間 0 → 19.37。
    - ① 5.5 + 0.815 = 6.315 で待つ: 人 1・2（6.6）の横で、通れない組。解けるのを待てば 6000 s 近く。頼んでも、待つ
      間に人が失う分が、1 人につき (7.75 − 0.815 ÷ 0.5) + 交換 10 = 16.12 s → 1 人分だけでも 7.75 + 16.12 = 23.87 以上。
    - ③ 奥の枕地へ: (34.5 + 33.685) ÷ 0.5 = 136.37 以上。手前へ出て、ほかの通路を渡る道も、渡る 40 m = 80 s 以上長い。
      ② は、19.37 に、相手の歩き 2 × 5.0 ÷ 0.79 = 12.66 が足される。
    → 手前へ出る。枕地までは 11 s で、満杯の 7.75 s より長いので、出る途中で相手が満杯になる。
    期待: 1〜15 tick 目は出ると決めたまま、y = 5.5 − 0.25 n（15 で 1.75）。16 tick 目（7.5〜8.0 s）に相手が満杯で
    待ち始める → その tick に決めが消え、台は向きを変えて寄る: y = 1.75 + 0.25 (n − 15)、受け渡しの距離
    2.0 − 0.8 = 1.2 の手前 5.0 − 1.2 = 3.8 で止まる（2.05 ÷ 0.25 → 9 tick = 24 tick 目）。その tick に受け渡しが
    始まる（10 s = 43 tick 目の終わりまで、そこにいる）。だれにも頼まない。"""
    w, phys = _leaving_world()
    r, tr = w.robots[0], w.traffic
    assert tr is not None
    for n in range(1, 44):
        _step(w, phys, range(3), n)
        assert w.pickers[0].phase is (P.PICKING if n <= 15 else P.WAITING if n <= 23 else P.EXCHANGING), n
        assert decide.leaving(tr, 0) == ((0, 0.0) if n <= 15 else None), (n, decide.leaving(tr, 0))
        y = 5.5 - 0.25 * n if n <= 15 else min(1.75 + 0.25 * (n - 15), 3.8)
        assert W.at(r.pos, 4.0, y), (n, r.pos)
        assert not tr.asking.get(0), (n, tr.asking.get(0))
        assert r.bin_count == (1 if n >= 24 else 0), n
    st = W.stats(w)
    assert (st.n_step_back, st.n_forced) == (0, 0)


def test_h10_old_decision_to_leave_does_not_drive_the_vehicle_out_for_the_next_partner() -> None:
    """(h10) 上の場面の続き: 出ると決めた事は、相手が満杯で待ち始めた時に終わっているので、次の相手への動きに
    残らない。位置だけで見る（覚えは読まない）。24 tick 目に受け渡しが始まった後（積載 2 箱のうち 1 箱）、配車が、
    同じ通路の人 2 (4.8, 6.6)（次の房 7.1。箱は空で、満杯まで 20 kg = 1,029 s）を次の相手にしたとする（配車が書く
    serving・相・goal だけを置く。見込んだ場所は 7.1）。台 3.8 は、相手の摘み終えた側。
    「台が相手の摘み終えた側にいる時は、相手の後ろ（横の範囲より離れた所）で待ち」→ 6.6 − 0.765 − 0.05 = 5.785 へ。
    途中の人 0 (3.2, 5.0) は 1 人なので、横を通れる。人 1・2 の 6.6 は、5.785 の横の範囲の外（0.815 > 0.765）。
    期待: 受け渡しは 10 s = 20 tick。始まりが、着いた時刻（24 tick 目の 0.05 ÷ 0.5 = 0.1 s）なら 44 tick 目の 0.1 s まで、
    その tick の終わりなら 44 tick 目の終わりまで（どちらかは計画書 §2 に無く、この場面で見る事でもないので、両方を
    許す）。だから 43 tick 目まで 3.8、その後は 3.8 + 0.25 (n − 44) 〜 4.0 + 0.25 (n − 44) の間で 5.785 へ寄り、遅い方
    でも 1.985 ÷ 0.25 → 8 tick = 52 tick 目に着いて、そこで待つ。手前の枕地へは、1 度も下がらない。"""
    w, phys = _leaving_world()
    r = w.robots[0]
    for n in range(1, 81):
        _step(w, phys, range(3), n)
        if n == 24:
            assert w.pickers[0].phase is P.EXCHANGING and W.at(r.pos, 4.0, 3.8), r.pos
            r.serving, r.phase, r.goal = 2, R.TO_PICKUP, (4.8, 7.1)
        elif n > 24:
            late = min(3.8 + 0.25 * max(n - 44, 0), 5.785)
            soon = min(4.0 + 0.25 * (n - 44), 5.785) if n >= 44 else 3.8
            assert r.pos[0] == pytest.approx(4.0), (n, r.pos)
            assert late - 1e-6 <= r.pos[1] <= soon + 1e-6, (n, r.pos)


@pytest.mark.parametrize("body, seed", [("w038", 71), ("w060", 82)])
def test_p4_asked_people_who_still_block_each_other_are_kept_asked(body: str, seed: int) -> None:
    """(p4)「みな歩き終えて、頼んだ人の入る通れない組が無くなった時に、みな終わる。頼んだ人どうしで組になった
    ままなら、歩く先を延ばして、頼み続ける」。乱数で置いた 4〜7 人（種は、読み手が外れを見つけた物）。どの tick でも、
    (1) 2 人以上へ頼んでいて、頼みが全部消えた tick に、その人どうしが、通路の両側で、畝に沿って横の範囲 × 2 以内に
    向かい合って（どちらも台の中心より先に）いる事は無い。(2) 頼みが消えて戻り始めた人に、戻る途中でまた頼まない。"""
    import random
    rnd = random.Random(seed)
    phys = W.phys_real(body, "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    r, tr = w.robots[0], w.traffic
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, 3.0))
    W.place(w, 0, (3.2, 34.0), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg = w.box_kg
    m, y, first = rnd.randint(4, 7), 8.0, []
    for pid in range(1, m + 1):
        if pid % 2:
            y += rnd.uniform(0, 5)
        yy, x = round(y + rnd.uniform(-1, 1), 1), (3.2 if rnd.random() < 0.5 else 4.8)
        if pid % 2 == 0:
            x = 8.0 - first[-1] if rnd.random() < 0.85 else x
        first.append(x)
        for _ in range(6):
            rnd.random()
        W.walker(w, pid, x, [yy], 6000.0 * W.RATE, 0.0)
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, 34.0)
    band, prev, freed = tr.rules.band(0), {}, set()
    for n in range(1, 200):
        traffic.begin_tick(w, 0.5)
        for q in range(m + 1):
            agents.step_picker(w, q, phys, (n - 1) * 0.5, 0.5)
        agents.step_robot(w, 0, phys, 0.5)
        now = dict(tr.asking.get(0, {}))
        freed = {q for q in freed if q in tr.displaced}
        assert not freed & set(now), (n, now)
        freed |= {q for q in prev if q not in now and q in tr.displaced}
        if len(prev) >= 2 and not now:
            left = [w.pickers[q].pos for q in prev if w.pickers[q].pos[1] > r.pos[1]]
            assert not any(a[0] != b[0] and abs(a[1] - b[1]) <= 2 * band for a in left for b in left), (n, left)
        prev = now
        if r.serving is None:
            return
    raise AssertionError("相手まで着かない")


def _set(body: str, y: float, partner: float):
    phys = W.phys_real(body, "kg20")
    w = W.lane_world(phys, "vsp_r20", r=1)
    for q in w.pickers:
        q.phase = P.DONE
    W.enter(w, 0, (4.0, y))
    W.place(w, 0, (3.2, partner), kg=0.0, phase=P.WAITING)
    w.pickers[0].crate_kg, w.pickers[0].cur_wait_s = w.box_kg, 100.0
    r = w.robots[0]
    r.serving, r.phase, r.goal = 0, R.TO_PICKUP, (3.2, partner)
    return phys, w, r


def _one(w, phys, n: int) -> None:
    traffic.begin_tick(w, 0.5)
    agents.step_picker(w, 0, phys, (n - 1) * 0.5, 0.5)
    agents.step_robot(w, 0, phys, 0.5)


@pytest.mark.parametrize("body", ["w038", "w060"])
def test_w4_hand_over_starts_at_the_time_of_arrival(body: str) -> None:
    """台 (4, 5.0) から、止まる所 20.0 − 1.2 = 18.8 の 0.1 m 手前 = 18.7 に置く。1 tick 目に 0.1 ÷ 0.5 = 0.2 s で着く
    → 交換はその時刻から。1 tick 目の残り 0.3 s は交換に使う → 交換の残り = 交換の秒 − 0.3。相手の待ちも 0.3 s 戻る。"""
    phys, w, r = _set(body, 18.7, 20.0)
    total = r.exchange_time if getattr(r, "exchange_time", None) else phys.robot.exchange_time
    _one(w, phys, 1)
    assert W.at(r.pos, 4.0, 18.8), r.pos
    assert w.pickers[0].phase is P.EXCHANGING
    assert r.busy_s == pytest.approx(total - 0.3, abs=1e-5)


@pytest.mark.parametrize("body", ["w038", "w060"])
def test_w4_partner_already_within_reach_is_served_without_moving(body: str) -> None:
    """相手の後ろ 1.0 m（1.2 m より近い）で満杯を待っていた台: 動かずに、0 s から受け渡す。1 tick 目に交換 0.5 s。"""
    phys, w, r = _set(body, 19.0, 20.0)
    total = r.exchange_time if getattr(r, "exchange_time", None) else phys.robot.exchange_time
    _one(w, phys, 1)
    assert W.at(r.pos, 4.0, 19.0), r.pos
    assert w.pickers[0].phase is P.EXCHANGING
    assert r.busy_s == pytest.approx(total - 0.5, abs=1e-5)
