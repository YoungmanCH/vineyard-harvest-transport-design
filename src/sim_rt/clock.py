"""時間の単一権威: t・dt・tick と固定休憩スケジュール（世界状態に時刻を散らさない）。"""
from __future__ import annotations
from dataclasses import dataclass

from ..domain.ports import BreaksParamsPort


@dataclass
class Clock:
    dt: float
    t: float = 0.0

    def tick(self) -> None:
        """1 刻み進める。"""
        self.t += self.dt


def in_break(breaks: BreaksParamsPort | None, t: float) -> bool:
    """wall 時刻 t が休止窓（昼休み等）か。breaks=None／enabled=False は常に False（＝休まない・OFF は素通り）。

    周期 P=work_block+break_dur。phase∈[0,work_block) が作業・[work_block,P) が休止。
    sim_rt は DES 層に依存しないため式だけ再掲（意味の単一ソースは sim.crew.LaborCalendar.in_break）。
    breaks=None は「休憩スケジュール未指定＝休まない」（休憩を持たない phys でも安全に呼べる）。
    """
    if breaks is None or not breaks.enabled:
        return False
    period = breaks.work_block + breaks.break_dur
    return (t % period) >= breaks.work_block


def work_elapsed(breaks: BreaksParamsPort | None, t: float) -> float:
    """[0, t] のうち作業に使えた秒＝**休憩を除いた経過時間**（makespan/eff はこれで測る＝休憩が指標に出ない）。

    OFF（None/enabled=False）は t そのもの＝byte 一致。周期ごとに work_block 秒だけ数え、端数周期は
    work_block で頭打ち（休止ぶんは数えない）。式は DES sim.crew.LaborCalendar.work_between(0,t) と同一。
    """
    if breaks is None or not breaks.enabled:
        return t
    period = breaks.work_block + breaks.break_dur
    full = int(t // period)
    return full * breaks.work_block + min(t - full * period, breaks.work_block)
