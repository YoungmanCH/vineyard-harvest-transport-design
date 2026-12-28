"""15-4（手収穫の葡萄畑の、乗り物のすれ違い・混雑）: 入口で並ぶ所と、入った側へ戻る時間の純関数。

要件は 計画書 15-sim-fixes/F9-passing-congestion.md §2 の (l3)(h7)。World や候補の状態を受け取らない（値だけ）。
長さは m、時間は s、速さは m/s。x は枕地に沿った位置、y は通路に沿った位置。
値（0.3・0.5 など）は、ここに書かない。呼ぶ側が、設定の値を引数で渡す。
書き手 daily-command-list-04（2026-12-22）。
"""
from __future__ import annotations

EPS = 1e-9          # 長さの比べの余裕 [m]

# ===== (l3) 入口で並ぶ所 =====
def queue_pitch(length: float, car_gap: float) -> float:
    """(l3) 並ぶ台 1 台分の長さ: 全長 + 乗り物どうしの間（0.5）。"""
    return length + car_gap


def queue_reach(n_cars: int, length: float, car_gap: float) -> float:
    """(l3) 入口の手前、この長さ以内まで来た台が、待つ順に入る: 台数 ×（全長 + 間）。"""
    return n_cars * queue_pitch(length, car_gap)


def queue_joins(dist_to_entrance: float, n_cars: int, length: float, car_gap: float) -> bool:
    """(l3) 通路に入れない台が、待つ順に入るか: 入口までの枕地の道のり ≤ 台数 ×（全長 + 間）。"""
    return dist_to_entrance <= queue_reach(n_cars, length, car_gap) + EPS


def queue_side(entrance_x: float, from_x: float) -> int:
    """(l3) 並ぶ側（+1 = 入口より x の大きい側、-1 = 小さい側）: 台の今の x（from_x）の側。

    入口の点にいる台は -1 を返すが、その台は queue_spot() がその場に止めるので、使われない。
    """
    return 1 if from_x > entrance_x + EPS else -1


def queue_spot(entrance_x: float, from_x: float, index: int, length: float,
               car_gap: float) -> float:
    """(l3) 順番 index（先頭 = 0）の台が止まる x（来た枕地の道の上。先の台の後ろ）。

    from_x は、台の今の x。順番は入口ごとに 1 本（左右のどちらから来た台も、同じ順）。
    並ぶ所 = entrance_x + 並ぶ側 × index ×（全長 + 間）。並ぶ側は queue_side()。先頭は入口の点。
    今の位置が、並ぶ所より入口に近い時（そこまで来てから、通路に入れなくなった台）は、今の位置を返す
    （下がらずに、その場で止まる。枕地の上では、台どうしの位置を見ない。(l4)）。
    入口の点にいる台も、その場で止まる。
    先の台の今の位置は読まない（先の台が、まだ入口へ向かって走っていても、自分の並ぶ所で止まる）。
    """
    if index < 0:
        raise ValueError("index は 0 以上")
    back = index * queue_pitch(length, car_gap)
    if abs(from_x - entrance_x) < back - EPS:
        return from_x
    return entrance_x + queue_side(entrance_x, from_x) * back


# ===== (h7) 人 1 人の横も通れない機体の、入った側へ戻る時間 =====
def return_s(y_done: float, y_entry: float, speed: float, entry_is_depot_side: bool,
             row_length: float) -> float:
    """(h7) 入口選びで (h5) の見込みに足す、戻る時間。

    用を済ませた所 y_done から、入った側の枕地 y_entry へ戻る時間 |y_done − y_entry| ÷ 速さ。
    入った側が拠点の側でなければ、ほかの通路を 1 本渡る時間（畝の長さ ÷ 速さ）も足す。
    """
    back = abs(y_done - y_entry) / speed
    if entry_is_depot_side:
        return back
    return back + row_length / speed
