"""測定の生データ記録（raw long-format の行スキーマ）と 1 実行ぶんの生レコード。

run 中に Recorder（sim 層）が貯め、下流の metrics.Metrics が指標を導出する対象。ドメイン実体
（Field/Robot など設計上の存在）ではなく測定の記録（観測値の入れ物）。sim が産み analysis が消費する
＝順方向依存になるよう sim 層に置く。`*Row` は long-format CSV（crates.csv / robots.csv）の 1 行に
対応する命名（1 CrateRow = crates.csv の 1 行）。RunRecord はそれら行を束ねた 1 実行ぶんのレコード。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..domain.models.field import Coordinate


@dataclass(frozen=True)
class MoveSegment:
    """1 エンティティの「ある状態で 1 経路を辿る区間」＝viz 再生の最小単位（2D 可視化用・任意）。

    sim がモデル化した動きを**そのまま**記録する: 移動区間は `t1 = t0 + len(path)/speed` を満たすよう
    emit され（viz は path を時間割合で辿るだけ＝見かけ速度が sim と一致）、停止区間は `path=(pos,)` の1点。
    viz は独自に経路や速度を再構成しない（忠実性を型・データ側で担保）。
    """
    entity: str                      # "robot:0" / "picker:3"（種別:ID）
    kind: str                        # 状態（RobotStatus/PickerStatus の値。色分けキー）
    t0: float                        # s 区間開始 wall 時刻
    t1: float                        # s 区間終了 wall 時刻
    path: tuple[Coordinate, ...]     # 区間の経路ポリライン（停止は1点）


@dataclass(frozen=True)
class RobotRow:
    """ロボ 1 台分の集計データ＝ robots.csv の 1 行。"""
    rid: int          # ロボ ID
    busy: float       # s   稼働時間（空車移動＋積荷移動＋交換＋荷下ろし）
    loaded: float     # s   積荷で移動した時間（満杯 crate を集荷拠点へ運ぶ往路）
    distance: float   # m   総走行距離
    n_served: int     # 件  運んだ crate 数


@dataclass(frozen=True)
class CrateRow:
    """箱(crate) 1 個分の生データ＝ crates.csv の 1 行（long-format）。

    1 箱の非生産時間は「ロボ回収」か「自己運搬」のどちらか一方だけが非ゼロ:
    - ロボ回収（通常）   : wait（ロボ到着待ち）＋ exchange（交換）。self_carry = 0。
    - 自己運搬（reject / self_transport）: 作業者が自分で集荷拠点へ運ぶ＝ self_carry のみ。wait = exchange = 0。
    """
    picker_id: int
    seq: int            # その人の crate 連番（0 始まり）
    harvest: float      # s  純収穫時間（この箱を摘み終えるまで）
    wait: float         # s  満杯→ロボ交換開始までの待ち（ロボ回収時のみ。自己運搬は 0）
    exchange: float     # s  ロボによる空箱⇄満杯箱の交換時間（ロボ回収時のみ。自己運搬は 0）
    # s  作業者が自分で満杯箱を集荷拠点へ運んだ非生産時間（往復歩行＋荷下ろし・その間は収穫停止）。
    #    reject/self_transport で自己運搬した箱のみ非ゼロ（ロボ回収なら 0）。
    self_carry: float
    t_done: float       # s  この箱の処理が完了した wall 時刻（throughput 曲線・待ち散布の x 軸に使う）


@dataclass
class RunRecord:
    """1 実行（条件 × 仕立て × 方式）分の生レコード。識別子＋生データ＋設計値だけを持つ（指標は持たない）。

    指標は metrics.Metrics.from_record(record) が下流で導出する（生＝ここ／値＝Metrics で責務分離）。
    crates/robots は早すぎる平均化をしない生データ。trace は 2D 可視化用の時刻つき状態（任意）。
    """
    cond: str
    training: str                        # 仕立て名（overhead/vsp…）＝比較軸。圃場幾何(cond)と直交。
    method: str
    R: int                               # ロボット数
    N: int                               # ピッカー数
    makespan: float                      # s
    crates: list[CrateRow]
    robots: list[RobotRow]
    design: dict                         # 実行前に確定する設計値 {rho, FO, T_cycle}
    trace: list[MoveSegment] = field(default_factory=list)   # 2D 可視化用の動き（record_trace 時のみ）
