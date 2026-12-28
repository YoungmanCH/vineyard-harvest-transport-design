"""滞留考慮型（待ち補正最近傍）: 割当コスト = 移動時間 − 滞留時間 が最小の待ち要求へ割当。

位置づけ: 即時要求を使う反応型(worker-led)の一変種。最近傍(距離)に滞留(待たせている時間)の
補正を足した二基準(効率＋公平性)の貪欲規則。新規の最適化手法ではなく、解釈しやすい反応型の代表。

根拠・データソース（二項を別系統で裏取り＝単一グループに偏らせない）:
    - 移動時間項 travel_s（近さ＝効率）: 反応型配車は最寄り/最短割当が定番。手収穫支援の反応型配車
    (Seyyedhasani ら Part II, Biosyst. Eng.)、実機ブドウ運搬の最近傍＋フリート均衡割当
    (Conejero ら 0023)。

    - 滞留項 dwell_s（待たせている時間を優先＝公平性／飢餓回避）: 待ち時間の最大-最小(max-min)を
    抑える公平化(Harman & Sklar 0027)、作業者待ち時間を主指標化(Pal ら 0026)。長く待つ要求の
    優先度を上げる「エイジング(aging)」は、スケジューリングにおける飢餓(starvation)回避の標準手法。

    - 合成: 両者を同一秒スケールで等重み合成（travel_s − dwell_s）。重み付けは未最適化（暫定）。

共通の貪欲割当（要求発生時／ロボ解放時に空きロボへ 1 台ずつ）は ReactiveBase。差分は _select のみ。
"""
from .base import ReactiveBase
from ..sim import Engine
from ..sim.state import PickerRuntime


class WaitAware(ReactiveBase):
    name = "wait_aware"

    def _select(self, sim: Engine, pending: list[PickerRuntime]) -> PickerRuntime:
        """割当コスト = travel_s − w·dwell_s が最小の待ち要求を選ぶ（同コストは pid 昇順で決定的）。

        travel_s: 集荷拠点→picker 片道移動時間（近いほど小＝効率）。
        dwell_s : 滞留時間 sim.t − 要求発生時刻（待たせているほど大 → コスト小＝公平性）。
        効率と公平性を秒スケールで重み w（= WAIT_AWARE_DWELL_WEIGHT・config）合成（w=1.0 で等重み）。
        """
        w = sim.state.physics.dispatch.wait_aware_dwell_weight

        def cost(p: PickerRuntime) -> float:
            return sim.travel_time(p) - w * (sim.t - sim.state.request_time_of(p))

        return min(pending, key=lambda p: (cost(p), p.pid))
