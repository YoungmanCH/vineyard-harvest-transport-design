"""(h5)(h10) 道の見込みの式（道を選ぶのは est/pick の 1 か所）。純関数（World や候補の状態を受け取らない）。時間は s、長さは m。

要件は 計画書 15-sim-fixes/F9-passing-congestion.md §2.3 の (h5)(h7)(h10)(h15)。見込み = 道のり ÷ 速さ + 台が失う時間 + 人が失う時間 × 重み。
通路ごとの「待つ」の秒は wait_est、「道を空けてもらう」の秒（台が遅れる・人が失う）は ask の単位が出す。
書き手 daily-command-list-71（2026-12-22）。
"""
from __future__ import annotations

WAIT, DETOUR, ASK = "wait", "detour", "ask"


def way_cost(length_m: float, speed: float, car_loss_s: float, person_loss_s: float,
             weight: float, back_s: float = 0.0) -> float:
    """(h5) 道 1 本の見込み = 道のり ÷ 速さ + 台が失う時間 + 人が失う時間 × 重み（+ (h7) の戻る時間）。"""
    return length_m / speed + car_loss_s + person_loss_s * weight + back_s


def early_way_cost(fill_s: float, length_m: float, speed: float, car_loss_s: float,
                   person_loss_s: float, weight: float, back_s: float = 0.0) -> float:
    """(h10) 満杯前に出た台の、待つ入口・出る枕地の見込み = max(相手が満杯になるまでの見込み, 道のり ÷ 速さ +
    台が失う時間) + 人が失う時間 × 重み（+ (h7) の戻る時間）。台の時間は、満杯までは数えない。"""
    return max(fill_s, length_m / speed + car_loss_s) + person_loss_s * weight + back_s
