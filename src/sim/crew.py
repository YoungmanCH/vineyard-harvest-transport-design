"""作業班（crew）と労働カレンダーの生成（Simulator に注入する労働モデル入力）。

旧 `Scenario`（rates＋v_walk＋calendar を1オブジェクトに混ぜ「シナリオ」と命名）は条件/実験シナリオと
境界が曖昧だったため廃止。境界を概念で分けた:
- `Crew`     : pid → 収穫速度 rate・積載歩行速度 v_walk（**誰がどの速さか**＝builder が純 Picker に渡す不変パラメータ）。
- calendar   : 固定休憩（LaborCalendar / None。**いつ休むか**＝schedule）。crew とは別概念として Simulator に直接渡す。

draw_rates/draw_walk_speeds（対数正規）が個人差を生成し、make_crew が同一シード規約で 1 班にまとめる。
「速度を乱数で引く」「休憩で収穫が止まる」以外に確率要素は無い（休憩は決定論・ロボ移動も決定論）。
"""
from __future__ import annotations
import math
import random
from dataclasses import dataclass

from ..domain.ports import PhysicsParams


@dataclass(frozen=True)
class LaborCalendar:
    """固定休憩スケジュール（時間ベース・全作業者同期）。

    純作業 `work_block` 秒ごとに `break_dur` 秒の休止（昼休み）を挟む周期 P=work_block+break_dur。
    収穫は work 窓でのみ進む。exp002 §3.1-B の簡略版（休止＝昼休みのみ）。既定では使わない（None）。
    """
    work_block: float    # s  連続作業の長さ（例 3.5h=12600）
    break_dur: float     # s  休止の長さ（例 1h=3600）

    def add_work(self, t: float, work: float) -> float:
        """wall 時刻 t から純作業 `work` 秒を消化し終える wall 時刻（休止を飛ばす）。"""
        P = self.work_block + self.break_dur
        cur, rem = t, work
        phase = cur % P
        if phase >= self.work_block:                 # いま休止中なら次の作業窓頭へ
            cur += (P - phase)
            phase = 0.0
        while rem > 1e-9:
            avail = self.work_block - phase           # 現窓に残る作業秒
            if rem <= avail:
                cur += rem
                rem = 0.0
            else:
                cur += avail + self.break_dur         # 窓を使い切り休止を飛ばす
                rem -= avail
                phase = 0.0
        return cur

    def in_break(self, t: float) -> bool:
        """wall 時刻 t が休止中（作業窓の外＝昼休み等）か。"""
        phase = t % (self.work_block + self.break_dur)
        return phase >= self.work_block

    def next_work_start(self, t: float) -> float:
        """t が休止中のとき、その休止が明けて作業を再開する wall 時刻（次の作業窓の頭）。"""
        P = self.work_block + self.break_dur
        return (math.floor(t / P) + 1) * P

    def work_between(self, t0: float, t1: float) -> float:
        """[t0, t1] のうち作業に使えた秒数（休止を除く）。"""
        if t1 <= t0:
            return 0.0
        P = self.work_block + self.break_dur

        def worked_until(t: float) -> float:          # [0,t] の累積作業秒
            full = int(t // P)
            base = full * self.work_block
            phase = t - full * P
            return base + min(phase, self.work_block)

        return worked_until(t1) - worked_until(t0)


@dataclass(frozen=True)
class Crew:
    """1 試行分の作業班（作業者ごとの速度パラメータ）。calendar は含めない（別経路で Simulator へ）。"""
    rates: list[float]                          # pid → crates/h

    # m/s  満杯運搬時の歩行速度。作業者ごと list（推奨）／全員同一 float／未設定（自己運搬不可）
    v_walk: float | list[float] | None = None

    @staticmethod
    def uniform(n: int, physics: PhysicsParams) -> "Crew":
        """全員 p̂（＝exp001＝決定論）。Simulator の既定クルー。p̂ は注入 physics.picker.harvest_rate。"""
        return Crew(rates=[physics.picker.harvest_rate] * n)

    def walk_speed(self, i: int) -> float | None:
        """pid i の満杯運搬時歩行速度 [m/s]。v_walk は list=個人別 / scalar=全員同一 / None（=自己運搬不可）。"""
        return self.v_walk[i] if isinstance(self.v_walk, list) else self.v_walk


def _draw_lognormal(n: int, mean: float, cv: float, seed: int) -> list[float]:
    """平均=mean・変動係数 CV=cv の対数正規を n 個引く（常に正）。cv≤0 なら全員 mean（決定論）。

        x = exp(μ + σ·z),  z~N(0,1),  σ = √ln(1+cv²),  μ = ln(mean) − σ²/2
    σ・μ をこう取ると E[x]=mean・CV=cv が厳密に成立する（負値クリップ等の magic number が不要）。
    """
    if cv <= 0:
        return [mean] * n
    rng = random.Random(seed)
    sigma = math.sqrt(math.log(1.0 + cv * cv))         # 対数空間の標準偏差（CV を保証）
    mu = math.log(mean) - 0.5 * sigma * sigma           # 平均を mean に合わせる
    return [math.exp(mu + sigma * rng.gauss(0.0, 1.0)) for _ in range(n)]


def draw_rates(n: int, u: float, seed: int, rate: float) -> list[float]:
    """各作業者の収穫速度を乱数で引く（exp002 §3.1-A）。平均 rate（p̂）・CV=u の対数正規。

    平均 E=rate・変動係数 CV=u が厳密に成立し常に正。u=0 なら全員 rate（決定論＝exp001）。
    rate は呼び出し側が注入する（physics.picker.harvest_rate ＝ make_crew が渡す）。
    """
    return _draw_lognormal(n, rate, u, seed)


def draw_walk_speeds(n: int, seed: int, mean: float, cv: float) -> list[float]:
    """各作業者の満杯運搬時の歩行速度 v_walk [m/s] を乱数で引く（reject/self_transport 用）。

    収穫速度と同じ対数正規（平均=mean・CV=cv）。基準は Peng 0001 Table7（満杯運搬 6 名:
    平均≈0.79 m/s・CV≈0.23）＝setup.yaml の picker.walk_speed_mean / walk_speed_cv。
    cv=0 なら全員 mean。収穫速度とは独立の乱数列（seed を別に与える）。mean/cv は呼び出し側が注入する。
    """
    return _draw_lognormal(n, mean, cv, seed)


# rates と v_walk を独立な乱数列にするシード差（同一 trial seed から seed / seed+OFFSET で引く）。
# 1e6 ＝ u>0 掃引の試行 seed 数（条件×u×rep＝O(10²)）を十分超える桁＝両系列が試行間で重ならない。
WALK_SEED_OFFSET = 1_000_000


def calendar_from_config(physics: PhysicsParams, enabled: bool | None = None) -> "LaborCalendar | None":
    """physics.breaks（休憩スケジュール）から固定休憩を作る。

    有効/無効は `enabled`（None なら physics.breaks.enabled を既定採用）。実験ごとに ON/OFF を
    上書きしたい場合（例: exp003 だけ休憩あり）に enabled を明示で渡す。OFF なら None（＝休憩なし）。
    """
    b = physics.breaks
    on = b.enabled if enabled is None else enabled
    return LaborCalendar(work_block=b.work_block, break_dur=b.break_dur) if on else None


def make_crew(n: int, u: float, seed: int, physics: PhysicsParams) -> "Crew":
    """1 試行分の作業班（収穫速度＋per-picker 歩行速度）を作る。

    rates と v_walk を同一 seed から独立に引く（v_walk は seed+WALK_SEED_OFFSET）。休憩(calendar)は
    crew と別概念なので含めない（Simulator に calendar= で別途渡す）。run_exp002 の掃引・viz はこの
    1 関数を使い、同じ (条件,u,seed) で同一クルーを再現する。p̂・歩行速度は注入 physics 由来。
    """
    return Crew(
        rates=draw_rates(n, u, seed, physics.picker.harvest_rate),
        v_walk=draw_walk_speeds(
            n,
            seed + WALK_SEED_OFFSET,
            physics.picker.walk_speed_mean,
            physics.picker.walk_speed_cv
        ),
    )
