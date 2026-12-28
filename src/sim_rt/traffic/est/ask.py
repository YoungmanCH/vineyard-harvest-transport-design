"""道を空けてもらう（cea15-4。手収穫の葡萄畑の、乗り物のすれ違い・混雑）: 純粋な計算だけ。

要件は 計画書 15-sim-fixes/F9-passing-congestion.md §2 の (h6)（だれに・いつ頼むか、頼まない相手、人が失う時間）と (p4)（歩く先）。
World や候補の状態は受け取らない。引数も返り値も値。書き手 daily-command-list-cc（2026-12-22）。

記号: y は通路に沿った位置 [m]（0 と height が枕地）。direction は乗り物の進む向き（+1・-1）。
s は「乗り物の中心から、進む向きに測った長さ」[m]（s = direction × (y − 乗り物の y)）。
band は横の範囲（全長 ÷ 2 + 0.5。(w5)）。時間は s、速さは m/s。
値（頼む時の 1.0 秒・余分に歩く 0.05 m・人の時間の重み 1.0）は、ここに書かない。呼ぶ側が渡す。
見込みの時刻 0 は「今」で、乗り物は今から speed で止まらずに走るとして出す（決めるだけに使う値）。
"""
from __future__ import annotations

from typing import Literal, NamedTuple, Sequence

from src.domain.vehicle import EPS

Kind = Literal["back", "onward", "waiting"]   # 人の種類（for_kind）


class Est(NamedTuple):
    """1 人に頼んだ時の見込み [s]。人が失う時間 = 歩く + 待つ + 戻る（(h6)）。"""
    delay_s: float   # 台が遅れる時間
    walk_s: float    # 人が、道を空けに歩く
    wait_s: float    # 人が、乗り物が通るか、用を済ませるのを待つ
    back_s: float    # 人が、元の所へ戻る

    @property
    def lost_s(self) -> float:
        """人が失う時間 = 歩く + 待つ + 戻る。"""
        return self.walk_s + self.wait_s + self.back_s


# ===== だれに頼むか（(h6)）=====
def can_ask(is_target: bool, target_allowed: bool, making_way_for_other: bool,
            stopped_by_other: bool) -> bool:
    """頼める人か。頼まない相手は、①その乗り物が向かっている相手（target_allowed = (h10) の
    「満杯を待つ場所」の ② の時だけは、頼む）、②ほかの台に道を空けている人、③道を空けようとして、
    ほかの台の横の手前で進めなかった人。

    交換の途中の人・休憩中の人は、ここでは真（交換が終わってから頼む。残りは exchange_delay で
    台の遅れに足す）。箱だけで通れない所は、頼める人がいない（呼ぶ側で、人の並びが空になる）。
    """
    if is_target and not target_allowed:
        return False
    return not (making_way_for_other or stopped_by_other)


def on_path(s_person: float, s_end: float, band: float) -> bool:
    """人 1 人の横も通れない機体の「行き先までの道にいる人」か: 0 ≤ s_person ≤ s_end + band。

    s_end は、道がその通路の中で終わる所（通り抜ける道なら、先の枕地）。止まった時に横の範囲に
    入る人（s_end + band まで）も入れる。機体の中心より後ろの人は、離れる向きなので入れない。
    """
    return -EPS <= s_person <= s_end + band + EPS


def pick_one(cands: Sequence[tuple[int, float, float, float]], weight: float) -> int:
    """向かい合う 2 人の間だけ通れない機体が、組のだれに頼むか。返すのは人の番号。

    cands は (番号, s_person, 台が遅れる時間, その人が失う時間)。「台が遅れる時間 + 重み × その人が
    失う時間」（1e-6 s に丸める）の小さい人。同じなら、進む向きの先にいる人（s_person の大きい人）、
    それも同じなら、番号の若い人。
    """
    def key(c: tuple[int, float, float, float]) -> tuple[float, float, int]:
        num, s_person, delay_s, lost_s = c
        return round(delay_s + weight * lost_s, 6), -s_person, num
    return min(cands, key=key)[0]


def exchange_delay(exchange_left_s: float, run_m: float, speed: float) -> float:
    """交換の途中の人に頼む時に、台の遅れに足す秒: 交換の残りのうち、台が、そこへ走って着くより後まで
    続く分 = max(0, 残り − 道のり ÷ 速さ)。run_m は、台の今の位置から、その人の横の範囲に着くまでの
    道のり（台が通路の外にいる時は、入口まで枕地を走る分も入れる。起点の決め 2026-12-23）。
    """
    return max(0.0, exchange_left_s - run_m / speed)


# ===== いつ頼むか（(h6)）=====
def to_band(s_obj: float, band: float) -> float:
    """機体の中心が、相手（s_obj）の横の範囲に着くまでの長さ [m]。もう中なら 0。"""
    return max(0.0, s_obj - band)


def ask_solo(dist_to_band: float, speed: float, lead_s: float) -> bool:
    """人 1 人の横も通れない機体: その人の横の範囲に着く lead_s（1.0）秒前になったら、頼む。"""
    return dist_to_band / speed <= lead_s + EPS


def ask_pair(dist_to_band: float, speed: float, walk_m: float, walk_speed: float,
             lead_s: float) -> bool:
    """向かい合う 2 人の 1 人に頼む時: その人が歩き終えて lead_s 秒後に乗り物が着くように
    （乗り物が横の範囲に着くまでの時間 ≤ 歩く時間 + lead_s になった時）。"""
    return dist_to_band / speed <= walk_m / walk_speed + lead_s + EPS


def ask_exit(dist_to_entrance: float) -> bool:
    """入口の枕地へ出てもらう時: 乗り物が入口に着いた時。"""
    return dist_to_entrance <= EPS


# ===== 歩く先（(p4)）=====
def _clamp(y: float, height: float) -> float:
    return min(max(y, 0.0), height)


def dest_solo(y_stop: float, direction: float, band: float, clear: float, height: float,
              passes_through: bool) -> float:
    """人 1 人の横も通れない機体に頼まれた人の、歩く先の y（乗り物の進む先）。

    道がその通路を通り抜けるなら、先の枕地。通路の中で用を済ませる道なら、止まる所 y_stop から
    band + clear（0.05）先。枕地を越えるなら、枕地。
    """
    if passes_through:
        return height if direction > 0 else 0.0
    return _clamp(y_stop + direction * (band + clear), height)


def dest_exit(direction: float, height: float) -> float:
    """入口の枕地（乗り物が入って来る側の端）の y。"""
    return 0.0 if direction > 0 else height


def dest_pair(y_other: float, direction: float, band: float, clear: float, height: float,
              blockers: Sequence[float]) -> float:
    """向かい合う 2 人の間だけ通れない機体に頼まれた人の、歩く先の y。

    残る人・箱 y_other から、乗り物の進む向きへ 2 × band + clear 先（= 機体の長さ + 1.05 m 先）。
    そこが、blockers（その人と通れない組になる、ほかの人・箱の y）のどれかから 2 × band 以内
    （同時に乗り物の横に並ぶ）なら、その人・箱の先へ。通路の端を越えるなら、枕地。
    """
    step = 2.0 * band + clear
    y = y_other + direction * step
    moved = True
    while moved and 0.0 < y < height:
        moved = False
        for b in blockers:
            if abs(y - b) <= 2.0 * band + EPS:
                y = b + direction * step
                moved = True
    return _clamp(y, height)


def exit_better(at_entrance: bool, forward: Est, exit_: Est, weight: float) -> bool:
    """人 1 人の横も通れない機体: 進む先でなく、入口の枕地へ出てもらうか。

    乗り物がまだ入口の枕地にいる時だけ、「台が遅れる時間 + 重み × 人が失う時間」が、入口へ出る方が
    小さければ真（1e-6 s に丸めて比べる。同じなら、進む先）。
    """
    if not at_entrance:
        return False
    cost_f = round(forward.delay_s + weight * forward.lost_s, 6)
    cost_e = round(exit_.delay_s + weight * exit_.lost_s, 6)
    return cost_e < cost_f


# ===== 人が失う時間（(h6)。歩く先ごと）=====
def _ask_at(dist_to_band: float, speed: float, ahead_s: float) -> float:
    """頼む時刻（今から）: 乗り物が横の範囲に着く ahead_s 秒前。もう過ぎていれば 0。"""
    return max(0.0, dist_to_band / speed - ahead_s)


def est_solo_through(s_person: float, s_far: float, band: float, speed: float,
                     walk_speed: float, lead_s: float, approach_m: float = 0.0) -> Est:
    """人 1 人の横も通れない機体・通り抜ける道: 人は、先の枕地（s_far）へ歩き、乗り物が出て来るまで待つ。

    approach_m は、台が枕地にいる時の、入口までの道のり（頼む時刻・着く時刻の両方に入る。(h5)(h6)）。
    頼む時刻 t0 = max(0, (s_person − band) ÷ 速さ − lead_s)。歩く = (s_far − s_person) ÷ 歩く速さ。
    人が枕地に着く tp = t0 + 歩く。乗り物が、何も無く枕地に着く tf = s_far ÷ 速さ。
    乗り物は、人が通路にいる間は、人の band 手前までしか進めないので、着くのは to = max(tf, tp + band ÷ 速さ)。
    台の遅れ = to − tf。待つ = to − tp。戻る = 歩く と同じ。
    """
    t0 = _ask_at(approach_m + to_band(s_person, band), speed, lead_s)
    walk = max(0.0, s_far - s_person) / walk_speed
    tp = t0 + walk
    tf = (approach_m + s_far) / speed
    to = max(tf, tp + band / speed)
    return Est(to - tf, walk, to - tp, walk)


def est_solo_stop(s_person: float, s_dest: float, s_stop: float, band: float, speed: float,
                  walk_speed: float, lead_s: float, service_s: float,
                  approach_m: float = 0.0) -> Est:
    """人 1 人の横も通れない機体・通路の中で用を済ませる道: 人は、止まる所の先（s_dest = dest_solo の所）
    へ歩き、乗り物が用を済ませて出て行くまで待つ。

    approach_m は、台が枕地にいる時の、入口までの道のり（頼む時刻・着く時刻の両方に入る。(h5)(h6)）。
    頼む時刻 t0 = max(0, (s_person − band) ÷ 速さ − lead_s)。歩く = (s_dest − s_person) ÷ 歩く速さ。
    tp = t0 + 歩く。乗り物が止まる所に着くのは ta = max(s_stop ÷ 速さ, tp)。台の遅れ = ta − s_stop ÷ 速さ。
    待つ = ta + service_s − tp。
    戻る: 乗り物は、入った側へ戻る（人 1 人の横も通れず、奥へ抜けない形）ので、人は、乗り物の後ろを歩く。
    元の位置に立てるのは、機体の中心が、元の位置の横を出た時（s_person − band まで戻った時）なので、
    戻る = max(歩く, (s_stop − (s_person − band)) ÷ 速さ)（起点の決め 2026-12-23）。
    """
    t0 = _ask_at(approach_m + to_band(s_person, band), speed, lead_s)
    walk = max(0.0, s_dest - s_person) / walk_speed
    tp = t0 + walk
    tf = (approach_m + s_stop) / speed
    ta = max(tf, tp)
    back = max(walk, max(0.0, s_stop - (s_person - band)) / speed)
    return Est(ta - tf, walk, max(0.0, ta + service_s - tp), back)


def est_exit(back_m: float, s_end: float, passes_through: bool, band: float, speed: float,
             walk_speed: float, service_s: float) -> Est:
    """人 1 人の横も通れない機体・入口の枕地へ出てもらう（時刻 0 = 乗り物が入口に着いて、頼んだ時）。

    back_m は、入口から人までの長さ。s_end は、入口から、道がその通路の中で終わる所まで。
    1 度の分: 歩く = back_m ÷ 歩く速さ。乗り物は、人が出るまで入口で待つので、台の遅れ = 歩く。
      待つ = 乗り物が入口を通り過ぎる（機体の中心が band だけ先へ出る）まで = band ÷ 速さ。
      戻る = 乗り物の後ろを歩く。元の位置に立てるのは、機体の中心が r = min(back_m + band, s_end) より
      先へ出た時（道の終わりに着いた時も）なので、
      戻り終える時刻 = max(歩く + band ÷ 速さ + 歩く, 歩く + r ÷ 速さ)、戻る = その時刻 − (歩く + band ÷ 速さ)。
    通り抜ける道は、この 1 度だけ。通路の中で終わる道は、乗り物が入った側へ戻るので、帰りにもう 1 度、
    道を空けてもらう: 人の秒（歩く・待つ・戻る）は、同じ式の 2 度分（起点の決め 2026-12-23。「用を済ませて
    出て来るまで枕地で待つ」形は、取り下げ）。台の遅れは、行きの 1 度分。service_s は使わない。
    """
    walk = back_m / walk_speed
    reach = min(back_m + band, s_end)
    t_in = walk + band / speed
    t_back = max(t_in + walk, walk + reach / speed)
    n = 1.0 if passes_through else 2.0
    return Est(walk, n * walk, n * band / speed, n * (t_back - t_in))


def est_pair(dist_to_band: float, walk_m: float, s_other: float, s_dest: float, s_end: float,
             band: float, speed: float, walk_speed: float, lead_s: float,
             service_s: float) -> Est:
    """向かい合う 2 人の間だけ通れない機体: 頼まれた人は、s_dest（dest_pair の所）へ walk_m 歩いて待つ。

    dist_to_band は、乗り物が、その組の横の範囲に着くまでの長さ。s_other は残る人・箱、s_end は、
    道がその通路の中で終わる所（通り抜ける道なら、先の枕地で、service_s = 0）。
    歩く = walk_m ÷ 歩く速さ。着くまで tb = dist_to_band ÷ 速さ。頼む時刻 t0 = max(0, tb − 歩く − lead_s)。
    tp = t0 + 歩く。台の遅れ d = max(0, tp − tb)（頼むのが間に合えば 0）。
    待ち終える時刻 te は（(h6) 2026-12-23 の決め: 待つのは、乗り物が、残った人の横を通り過ぎるまで）、
      歩く先が、道の終わり（先の枕地。s_dest = s_end）: d + s_end ÷ 速さ + service_s（(p4) 枕地へ出て空けた人は、
        乗り物がその枕地へ出て来るまで、枕地で待つ）
      乗り物が、残る人の横を通り過ぎる時（s_end ≥ s_other + band）: d + (s_other + band) ÷ 速さ
        （その後、戻り始める。自分の横を乗り物が通る間は「よけた時間」で、見込みに入れない）
      そのほか（残る人の横で、道が終わる）: d + s_end ÷ 速さ + service_s（用を済ませるまで）
    待つ = max(0, te − tp)。戻る = 歩く と同じ。よける 5 s は入れない（(h5)）。
    """
    walk = walk_m / walk_speed
    tb = dist_to_band / speed
    tp = _ask_at(dist_to_band, speed, walk + lead_s) + walk
    delay = max(0.0, tp - tb)
    if abs(s_dest - s_end) <= EPS:                        # 先の枕地へ出て待つ人: 乗り物が、その枕地へ出て来るまで
        te = delay + s_end / speed + service_s
    elif s_end >= s_other + band - EPS:
        te = delay + (s_other + band) / speed
    else:
        te = delay + s_end / speed + service_s
    return Est(delay, walk, max(0.0, te - tp), walk)


def for_kind(est: Est, kind: Kind, planned_walk_s: float) -> Est:
    """人の種類ごとに、人が失う時間を直した見込みを返す（起点の決め 2026-12-22。台の遅れは変えない）。

    "back"（元の位置へ戻る人）: 歩く + 待つ + 戻る（そのまま）。
    "onward"（歩いて行く先のある人。次の房へ歩く・自分で運ぶ。戻らない）:
      歩く + 待つ − もともと歩くはずだった分 planned_walk_s（0 より小さくしない）。
      返す Est は、戻る = −min(planned_walk_s, 歩く + 待つ)（lost_s が、上の値になる）。
    "waiting"（ロボットを待って立っている人）: 0（失う時間が無い。秒は待ちに数える。(h10)(p2)）。
    """
    if kind == "waiting":
        return Est(est.delay_s, 0.0, 0.0, 0.0)
    if kind == "onward":
        out = est.walk_s + est.wait_s
        return Est(est.delay_s, est.walk_s, est.wait_s, -min(planned_walk_s, out))
    return est
