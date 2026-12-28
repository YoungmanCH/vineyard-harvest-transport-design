"""per-crate イベント記録（分布図 T2 用）と、その効率 4 集計（aggregate_crates・doc05）。

`CrateEventRecorder` は engine が毎 tick 呼ぶ `capture(w, t)` で World の per-picker 相遷移を読み、
1 箱ごとのイベント（満杯時刻・解決時刻・収穫時間・運搬種別・満杯位置）を起こす。**tick ロジックは一切変えない**
（World を読むだけ＝metrics 経路と byte 一致）。満杯＝相が解決サイクル（WAITING/EXCHANGING/SELF_*）へ入った tick、
**解決＝作業者が箱を手放して収穫に戻った tick（PickerRT.resumed が増えた tick。改訂 2）**＝待ち＋交換（ロボ）／自己運搬往復（self）の全 overhead が
過ぎた点（doc05：downtime を Peng の wait_i+e_i+sc_i に一致させる）。収穫時間は phase_s[PICKING] の箱間差分。
cea09: 追従では、満杯と同じ tick に箱を手放して収穫に戻ることがある。その箱は、非収穫 0 秒の 1 箱として起こす。
"""
from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, median

from .state import P, World


@dataclass(frozen=True)
class CrateEvent:
    """1 箱の生涯（満杯→解決）の測定値。"""

    picker_id: int
    seq: int           # その作業者の何箱目か（0 始まり）
    t_full: float      # 満杯になった時刻 [s]
    t_done: float      # 集荷（ロボ交換）/ 搬入（自己運搬）で解決した時刻 [s]
    harvest_s: float   # この箱の純収穫時間 [s]（pick_s の箱間差分）
    mode: str          # "robot"（ロボ交換）| "self"（自己運搬）
    fill_x: float
    fill_y: float
    break_s: float = 0.0   # この箱の解決サイクル [t_full,t_done] に挟まった固定休憩 [s]（downtime から除外・doc06/02 §11）

    @property
    def downtime_s(self) -> float:
        """満杯→解決までの非収穫時間 [s]（robot＝ロボ待ち／self＝運搬往復）。**固定休憩は含めない**（休憩は配車の非効率でない）。"""
        return (self.t_done - self.t_full) - self.break_s

    @property
    def eff(self) -> float:
        """この箱の効率＝収穫 /（収穫＋非収穫）[-]。"""
        cycle = self.harvest_s + self.downtime_s
        return self.harvest_s / cycle if cycle > 0 else 0.0


@dataclass(frozen=True)
class CrateAgg:
    """per-crate イベント列 → 収穫効率の 4 集計（箱が主・Peng Eq.14）。均一なら一致・不均一で割れる（doc05 §2）。

    idle は箱周期 [t_full, t_done] の外（最後の箱の解決後にのみ DONE）なので、どの eff_i にも構造的に入らない。
    """

    n_crates: int
    eff_box: float      # 主＝mean_i(eff_i)（箱を等重み・FORMULAS §7.1）
    eff_pooled: float   # micro＝Σh_i / Σ(h_i+down_i)（時間で重み付け）
    eff_macro: float    # 作業者 macro＝mean_p(pooled_p)（人を等重み）
    eff_median: float   # 箱効率の中央値（外れ値に頑健）


def aggregate_crates(events: Sequence[CrateEvent]) -> CrateAgg:
    """CrateEvent 列を 4 集計へ集約する純関数（World/matplotlib 非依存＝直接テスト可能・doc05 T1/T2）。空は全 0。"""
    if not events:
        return CrateAgg(0, 0.0, 0.0, 0.0, 0.0)
    effs = [e.eff for e in events]
    tot_h = sum(e.harvest_s for e in events)
    tot_cycle = sum(e.harvest_s + e.downtime_s for e in events)
    by_pid: dict[int, tuple[float, float]] = {}                    # picker_id → (Σh, Σcycle)
    for e in events:
        h, c = by_pid.get(e.picker_id, (0.0, 0.0))
        by_pid[e.picker_id] = (h + e.harvest_s, c + e.harvest_s + e.downtime_s)
    picker_effs = [h / c for h, c in by_pid.values() if c > 0]
    return CrateAgg(len(events), fmean(effs),
                    (tot_h / tot_cycle) if tot_cycle > 0 else 0.0,
                    (fmean(picker_effs) if picker_effs else 0.0), median(effs))


# 満杯→解決の非収穫サイクル（待ち/交換/自己運搬。cea21: 段差へ運ぶ・段差から戻る）
_RESOLVE = (P.WAITING, P.EXCHANGING, P.SELF_TO_DEPOT, P.SELF_RETURN, P.STEP_OUT, P.STEP_BACK)
_SELF = (P.SELF_TO_DEPOT, P.SELF_RETURN)                              # 解決直前がこの相なら自己運搬


class CrateEventRecorder:
    """毎 tick の World から per-crate イベントを再構成する記録器（FrameRecorder と同じ capture/finalize 口）。"""

    def __init__(self) -> None:
        self.events: list[CrateEvent] = []
        self._base_pick_s: list[float] = []                       # 前箱完了時の pick_s
        # 開いている箱 (t_full, fill_x, fill_y, break0)。無ければ None
        self._open: list[tuple[float, float, float, float] | None] = []
        self._seq: list[int] = []
        self._resumed: list[int] = []                             # 改訂 2: 前の tick までの resumed
        self._mode: list[str] = []                                # 改訂 2: 開いている箱の運び方（robot / self）
        self._ready = False

    def _init(self, w: World) -> None:
        n = len(w.pickers)
        self._base_pick_s = [0.0] * n
        self._open = [None] * n
        self._seq = [0] * n
        self._resumed = [p.resumed for p in w.pickers]            # 改訂 2
        self._mode = ["robot"] * n                                # 改訂 2
        self._ready = True

    def _emit(self, pid: int, p, t_done: float, mode: str) -> None:
        t_full, fx, fy, break0 = self._open[pid]  # type: ignore[misc]
        harvest = p.phase_s[P.PICKING]            # 純収穫時間は phase_s[PICKING]（旧 pick_s）。箱間差分を起こす。
        break_s = p.phase_s[P.BREAK] - break0     # [t_full,t_done] に積まれた固定休憩（downtime から除外・OFF なら 0）
        self.events.append(CrateEvent(pid, self._seq[pid], t_full, t_done,
                                      harvest - self._base_pick_s[pid], mode, fx, fy, break_s))
        self._base_pick_s[pid] = harvest
        self._seq[pid] += 1
        self._open[pid] = None

    def capture(self, w: World, t: float) -> None:
        if not self._ready:
            self._init(w)
            return
        for pid, p in enumerate(w.pickers):
            if self._open[pid] is not None:
                # 改訂 2: close＝箱を手放して収穫に戻った（resumed が増えた）。t_done=この tick。
                #   1 tick の中で相が続けて変わるので、tick の終わりの相だけでは戻ったことを取りこぼす
                #   （最後の箱の後にそのまま DONE、または戻った直後に最後の部分箱でまた待ち）。
                if p.resumed > self._resumed[pid]:
                    # cea15 F18: 待ってから手元に置いた箱（held_n > 0）は、自分で運ぶ箱
                    self._emit(pid, p, t, "self" if p.held_n > 0 else self._mode[pid])
                elif p.phase in _SELF:                            # 開いている箱の運び方を覚える
                    self._mode[pid] = "self"
                elif p.phase is P.EXCHANGING:
                    self._mode[pid] = "robot"
            elif p.resumed > self._resumed[pid]:
                # cea09: 満杯になった tick のうちに箱を手放して収穫に戻った（追従。付いているロボットに 0 秒で載せた）。
                #   開く・閉じるを同じ tick で起こす（非収穫 0 秒の 1 箱）。ほかの方式は、手放すまでに必ず tick の
                #   終わりをまたぐ（待つ・交換する・置く・自分で運ぶの相で tick を終える）ので、ここは通らない
                #   cea15 F18: 自分で運ぶと決めて手元に置いた箱も、ここを通る（非収穫 0 秒の 1 箱。運び方は self）。
                self._open[pid] = (t, p.pos[0], p.pos[1], p.phase_s[P.BREAK])
                self._emit(pid, p, t, "self" if p.held_n > 0 else "robot")   # cea15 F18: 満杯と同じ tick に手元に置いた箱は self
            self._resumed[pid] = p.resumed
            # open: 解決サイクルの中にいて、開いている箱が無い（満杯で待ち／交換／自己運搬開始）。t_full=この tick。
            if self._open[pid] is None and p.phase in _RESOLVE:
                # cea21: 段差へ運んだ箱の満杯の場所は、元の場所（p.home）。自分で運ぶ相で開く箱は、従来どおり今いる場所
                fx, fy = p.pos if (p.home is None or p.phase in _SELF) else p.home
                self._open[pid] = (t, fx, fy, p.phase_s[P.BREAK])               # break0＝open 時の休憩累積
                self._mode[pid] = "self" if p.phase in _SELF else "robot"

    def finalize(self, w: World, t: float) -> None:
        """終端で未解決（待ち/交換/自己運搬中に max_t 到達等）の箱を emit する。現在相で robot/self を判定。"""
        if not self._ready:
            return
        for pid, p in enumerate(w.pickers):
            if self._open[pid] is not None:
                self._emit(pid, p, t, "self" if p.phase in _SELF else "robot")
