"""配車方針（差し替え可能）＝空きロボを未処理の満杯要求へ割り当てる（DES dispatchers の tick 版）。

各 tick、engine が step_robot の前に呼ぶ。割当は robot.serving（担当 pid）＋phase=TO_PICKUP で表す。
状態遷移（移動・交換）は agents、実行ループは engine。policy は「誰がどの要求を取るか」だけ。
置き運用（cea07・GroundOldest）だけは、相手が畝に置かれた箱なので、割当を robot.target（箱）＋phase=TO_PICKUP で表す。
cea09: 区域固定（ZonePredictiveAdaptive）は、History の決まりを組ごとに当てる。追従（Follow・FollowDrop）は、相手が
決まっている（robot.mate）ので serving を使わず、付く・離れるを robot.attached で表す。
混雑の世界（cea15 F22）だけは、混雑の本体が読む serving・goal も書く。
"""
from __future__ import annotations
import bisect
import math
from dataclasses import dataclass
from typing import Protocol

from ..domain import geometry
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams
from . import agents
from . import haul                                            # cea14: 人が運転する乗り物
from . import kinematics as kin
from . import predict
from . import remote                                         # cea16-2: 人が空くまでの秒の見込み
from . import traffic                                        # cea15 F9: すれ違いと混雑
from . import transport_choice
from .kinematics import EPS
from .state import P, R, Request, RobotRT, World
from .state import GroundCrate                               # cea07: 畝に置かれた箱


class Policy(Protocol):
    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        """idle ロボに担当（serving＋TO_PICKUP）を与える。reactive は t 無視・予測型は t で早出し判定。

        cea09: 区域を分けた世界で使う方式は、クラスに grouped = True を持つ（runner が読んで、区域つきの世界を作る）。
        """
        ...


def _has_room(r: RobotRT, phys: PhysicsParams) -> bool:
    """荷台に空きがあるか（cea15 F11）。積載 1 箱では、箱を積んだロボットはいつも満載なので偽。"""
    return r.bin_count < getattr(phys.robot, "bin_capacity", 1)


def _recall(w: World, r: RobotRT, pid: int | None = None) -> None:
    """拠点へ向かっているロボットを次の相手・箱へ当てる時に、呼び戻した回数を数える（cea15 F11。記録だけ）。

    当てる直前に呼ぶ（相が TO_DEPOT でなければ、何もしない）。pid は当てる相手の作業者（置き運用の箱なら None）。
    cea03 の記録「空きを残した交換の後の行き先」で、この拠点行きを「拠点」と数えていれば（noted_depot）、
    その 1 回を、相手が満杯で待つ人なら「満杯で待つ人」、ほかは「満杯前の人」に数え直す（3 つの合計は変わらない）。
    """
    if r.phase is not R.TO_DEPOT:
        return
    r.n_recalled += 1
    if r.noted_depot:
        r.noted_depot = False
        r.n_next_depot -= 1
        if pid is not None and w.pickers[pid].phase is P.WAITING:
            r.n_next_full += 1
        else:
            r.n_next_early += 1


def _free(w: World, phys: PhysicsParams) -> list[RobotRT]:
    """担当なしで次の集荷を受けられるロボ: 拠点で IDLE、または交換直後で荷台に空きあり（AT_PICKUP・cea02）。

    κ=1 では AT_PICKUP が生じないので、従来の _idle（IDLE のみ）と同じ集合になる。
    cea15 F11: 荷台に空きを残して拠点へ向かっているロボット（TO_DEPOT で、満載でない）も受けられる。拠点へ
    向かい始めた後に出た要求・置かれた箱へ、途中から向かう（呼び戻し）。満載のロボットは、従来どおり入らない。
    κ=1 では、TO_DEPOT のロボットはいつも満載なので、従来と同じ集合になる。
    cea10: 拠点が動いた後、新しい位置へ空で向かっているロボット（RETURNING）も受けられる。この関数を使う配車
    （Fifo・Nearest・WaitAware・GroundOldest）は自分ではロボットを RETURNING にしないので、隅に固定の世界では
    従来と同じ集合になる。
    """
    return [r for r in w.robots
            if r.serving is None and (r.phase in (R.IDLE, R.AT_PICKUP, R.RETURNING)
                                      or (r.phase is R.TO_DEPOT and _has_room(r, phys)))]


def full_order_mode(phys: PhysicsParams) -> str:
    """満杯の人の配車順（cea02 (D)）。dispatch.full_order が単一の出所。持たない物理（旧テスト）は pid。

    pid（既定。会議版と 01 の順）| fifo（満杯になった順。満杯の人へ向かっているロボットを付け替えない）
    | nearest（近い順）| wait_aware（待ちを見た順）（cea15 F14）。読む所は transport_choice.full_order_mode の 1 つ
    （先読みの見積りと同じ関数）。
    """
    return transport_choice.full_order_mode(phys)


def early_mode(phys: PhysicsParams) -> str:
    """満杯前の人へロボットを出す決まり（cea15）。dispatch.early が単一の出所。持たない物理（旧テスト）は legacy。

    legacy（既定。会議版と 01）| path（満杯の時刻と場所を見込み、ロボットの今の場所からの走る時間で出す）。
    """
    return getattr(getattr(phys, "dispatch", None), "early", "legacy")


def second_on(phys: PhysicsParams) -> bool:
    """cea15 F19（15-9）: 最後の端数の箱に 2 台めを先に出すか。dispatch.second_robot が単一の出所。持たない物理（旧テスト）は偽。"""
    return bool(getattr(getattr(phys, "dispatch", None), "second_robot", False))


@dataclass(frozen=True)
class _Early:
    """early: path の配車の前半の結果（cea15。状態は変えない）。"""
    pairs: list[tuple[int, RobotRT]]     # この tick に当てる（相手, ロボット）。満杯で待つ人が先、満杯前の人が後
    kept: set[int]                       # ロボットが向かい続ける相手
    free: list[RobotRT]                  # この tick に当てられるロボット（当てる前。番号順）
    fill: dict[int, float]               # 満杯前の人が満杯になる（または摘む物が尽きる）までの見込み [s]
    goal: dict[int, Coordinate]          # 満杯前の人の、その時の場所の見込み
    due: list[int]                       # 期限が来ている満杯前の人: ロボットが向かっている・この tick に出す・ロボットが残っておらず出せない
    seconds: list[tuple[int, RobotRT]]   # cea15 F19: この tick に 2 台めとして当てる（相手, ロボット）。second_robot が偽なら空
    second: list[RobotRT]                # cea15 F19: 2 台めの役のロボット（向かい続ける台と、この tick に当てる台）
    after: dict[int, float]              # cea15 F19: 次の箱が最後の端数の箱になる人の、その箱が尽きるまでの見込み [s]
    goal2: dict[int, Coordinate]         # cea15 F19: 同じ人の、その箱が尽きる場所の見込み


def _unclaimed(w: World) -> list[Request]:
    claimed = {r.serving for r in w.robots if r.serving is not None}
    return [q for q in w.requests if q.pid not in claimed]


class Fifo:
    """最古の要求から（requests は満杯発生順に append）。"""

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        for r in _free(w, phys):
            pend = _unclaimed(w)
            if not pend:
                break
            _recall(w, r, pend[0].pid)
            r.serving, r.phase = pend[0].pid, R.TO_PICKUP


class Nearest:
    """ロボ現在地に最も近い要求から。"""

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        for r in _free(w, phys):
            pend = _unclaimed(w)
            if not pend:
                break
            q = min(pend, key=lambda q: geometry.field_distance(
                r.pos, q.pos, w.field.H, w.vehicle_pitch))
            _recall(w, r, q.pid)
            r.serving, r.phase = q.pid, R.TO_PICKUP


class WaitAware:
    """滞留考慮: cost = travel_time − w·dwell を最小化（dwell = 当該ピッカーの wait_s）。

    待たせている要求ほど cost が下がり優先される。w は phys.dispatch.wait_aware_dwell_weight。DES wait_aware と同式。
    """

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        weight = phys.dispatch.wait_aware_dwell_weight
        for r in _free(w, phys):
            pend = _unclaimed(w)
            if not pend:
                break

            def cost(q: Request) -> float:
                travel = geometry.field_distance(
                    r.pos, q.pos, w.field.H, w.vehicle_pitch) / kin.value_or(r.speed, phys.robot.speed)
                return travel - weight * w.pickers[q.pid].phase_s[P.WAITING]   # dwell＝待ち時間（旧 wait_s）
            q = min(pend, key=cost)
            _recall(w, r, q.pid)
            r.serving, r.phase = q.pid, R.TO_PICKUP


def _dispatch_order(now: float, full_pids: list[int],
                    cand: list[tuple[int, float, float]]) -> list[int]:
    """配車の urgency 順を返す純関数（World 非依存＝選択ポリシーの単一ソース・直接テスト可能）。

    full_pids: 既に満杯(WAITING)の picker＝最優先・即時。
    cand: 未満杯候補 (pid, full_at, travel)。出発期限 dep=full_at−travel が到来（now≥dep）したものを
    dep 昇順で返す（dep 小＝遠い/早い picker が先＝距離ベース先発で欠陥A を断つ）。
    """
    due = sorted((fa - tv, pid) for pid, fa, tv in cand if now >= fa - tv - EPS)
    return list(full_pids) + [pid for _, pid in due]


def aged_order(full_pids: list[int], requests: list[Request]) -> list[int]:
    """満杯 picker を要求発生の古い順に並べる純関数（aging 優先の単一ソース・exp008 設計書01 §4）。

    requests は WAITING 化と同時に append・解決（交換/自己運搬開始）で除去（agents.py）＝順序は
    「現在の箱が満杯になった順」そのもの。1 pid につきエントリは高々 1（WAITING 中に再満杯は無い）。
    requests に無い pid（通常経路では生じない）は末尾＝安全側。
    """
    rank = {q.pid: k for k, q in enumerate(requests)}
    return sorted(full_pids, key=lambda i: rank.get(i, len(requests)))


def _fill_rate(w: World, pick_rate: float) -> float:
    """摘んでいる間の速さ [kg/s] から、房の間の歩きを含めた「箱が満ちていく速さ」[kg/s] にする（改訂 2）。

    1 kg あたり 1/pick_rate 秒摘み、w.walk_s_per_kg 秒歩く。満杯の見込み（predict.time_to_full）はこの速さで出す。
    w.walk_s_per_kg が 0（較正しない物理・World を直接作るテスト）なら pick_rate のまま＝従来と同じ。
    """
    return pick_rate / (1.0 + pick_rate * w.walk_s_per_kg)


class _Predictive:
    """予測型: 満杯予測に間に合うよう先発する。配車順は _dispatch_order（純関数）が決め、本メソッドは
    毎 tick の need↔robot マッチング（コミット・再割当・帰還）だけを担う（u 非依存の単一規則・doc29）。

    rate 推定（_rate）だけが3変種の差（predictive=平均/oracle=真値/adaptive=履歴）。u=0 は3種一致（H7）。
    飽和時の満杯間優先は _full_order フックが差し替え点（既定＝pid 列挙順＝現行不変・exp008 設計書01）。
    """

    def _full_order(self, w: World, full_pids: list[int]) -> list[int]:
        """満杯(WAITING) picker の優先順。既定は恒等（pid 列挙順）＝既存 3 変種は byte 一致。"""
        return full_pids

    def _plan(self, w: World, phys: PhysicsParams, t: float,
              pids: list[int] | None = None, robots: list[RobotRT] | None = None,
              ) -> tuple[list[int], set[int], list[RobotRT], dict[int, float], list[int]]:
        """配車の前半（状態を変えない・cea02）: 回る相手の上位 top、ロボットが向かい続ける相手 kept、空いている
        ロボット free（番号順）、満杯前の人が満杯になるまでの見込み fill [s]、出る期限が来ている満杯前の人 due
        （期限の早い順。ロボットが向かっている人も含む。cea03 の記録が人数を読む）。

        dispatch（下）と、自分で運ぶかの見積り（gate_view → transport_choice）が同じ結果を使う。式と順は 01 の
        dispatch の 1)・2) の前半のまま。
        cea09: pids・robots を渡すと、その作業者（番号の昇順）とそのロボットだけで、同じ決まりを当てる（区域固定が
        組ごとに呼ぶ）。渡さなければ全員・全台で、従来と同じ結果になる。
        """
        if early_mode(phys) == "path":                                           # cea15: 見込んだ場所へ、ロボットの今の場所から出す
            e = self._early_plan(w, phys, t, pids, robots)
            return [pid for pid, _ in e.pairs], e.kept, e.free, e.fill, e.due
        depot, speed = w.field.depot, phys.robot.speed
        fifo = full_order_mode(phys) == "fifo"                                   # cea02 (D)
        ids = range(len(w.pickers)) if pids is None else pids                    # cea09: 見る作業者（番号の昇順）
        bots = w.robots if robots is None else robots                            # cea09: 見るロボット（番号の昇順）

        # 1) needs（urgency 順）。travel は depot 基準＝due 判定の定義（割当ロボ位置と独立）。
        waiting = [i for i in ids if w.pickers[i].phase is P.WAITING]
        full_pids = aged_order(waiting, w.requests) if fifo else self._full_order(w, waiting)   # cea02 (D)
        fill = {
            i: predict.time_to_full(w.pickers[i], w.box_kg, self._rate(w, phys, i))
            for i in ids
            # 満杯(WAITING)は full_pids・完了(DONE)は対象外・自己運搬中(SELF_*)は本人が解決＝need でない
            #   （reject 合成で満杯保持の SELF_TO_DEPOT を time_to_full≈0 の幻の need と誤認しロボが追うのを断つ・§2.1）。
            #   reject しない予測3変種では SELF_* が起きず no-op＝byte 一致（T7 が番人）。
            #   cea10: 拠点を動かしている人（DEPOT_PUSH）は摘んでいないので、戻るまで need にしない。
            if w.pickers[i].phase not in (P.WAITING, P.DONE, P.SELF_TO_DEPOT, P.SELF_RETURN, P.DEPOT_PUSH)
            and w.pickers[i].held_n == 0                                 # cea15 F18: 手元に満杯の箱がある人は、need でない
        }
        cand = [
            (i, t + fill[i],
             geometry.field_distance(depot, w.pickers[i].pos, w.field.H, w.vehicle_pitch) / speed)
            for i in fill
        ]
        needs = _dispatch_order(t, full_pids, cand)

        # 2) 充足可能な上位 K 件を K 台（満載で運んでいるロボット以外）へマッチング
        #    cea15 F11: 荷台に空きを残して拠点へ向かっているロボットも入れる（途中から次の相手へ向かえる）
        directable = [r for r in bots if r.phase is not R.TO_DEPOT or _has_room(r, phys)]
        top = needs[:len(directable)]
        top_set = set(top)

        kept: set[int] = set()            # top の need へ既に向かうコミットは維持（u=0・R≥N で安定＝churn ゼロ）
        free: list[RobotRT] = []
        for r in directable:
            # cea02 (D): 満杯になった順では、満杯で待つ人へ向かっているロボットを、上位から外れても付け替えない
            commit = r.serving in top_set or (fifo and not transport_choice.takes_full_next(w, r))
            if r.phase is R.TO_PICKUP and commit and r.serving not in kept:
                kept.add(r.serving)
            else:
                free.append(r)
        return top, kept, free, fill, needs[len(full_pids):]

    def _early_plan(self, w: World, phys: PhysicsParams, t: float,
                    pids: list[int] | None = None, robots: list[RobotRT] | None = None) -> _Early:
        """early: path の配車の前半（cea15。状態を変えない）。pids・robots の意味は _plan と同じ。

          1. 満杯前の人ごとに、満杯になる（または摘む物が尽きる）時刻と場所を見込む（predict.forecast）。
          2. 相手へ向かっているロボットは、相手がまだ要る限り、向かい続ける（kept）。満杯で待つ人へ向かう
             ロボットは付け替えない。ほかの当てられるロボットが free。
          3. ロボットが向かっていない満杯の人が free より多ければ、満杯前の人へ向かっているロボットを、相手の
             満杯の見込みが遅い順に外して free に足す（足りるか、外せるロボットが無くなるまで）。
          4. 満杯で待つ人を、満杯になった順に、相手にいちばん近い free のロボットへ当てる（従来と同じ選び方）。
             cea15 F14: full_order が nearest なら、走る秒がいちばん小さい（人, ロボット）の組から。wait_aware なら、
             走る秒 − 重み × その箱で待った秒 がいちばん小さい組から。同じ値なら、満杯になったのが早い人の組。
          5. 残った free のロボットを、満杯前の人へ出す。人ごとに、見込んだ場所へいちばん早く着けるロボット
             （荷役の残り ＋ 今の場所からの走る秒）を選ぶ。そのロボットが、拠点に寄ってから（積んでいれば
             降ろしてから）その場所へ行くのに掛かる秒を引いて、余裕 = 見込みの秒 − 拠点に寄って行く秒 を出す。
             余裕がいちばん小さい人から、余裕が 0 以下なら当てる（拠点に寄っていては間に合わない。今、直接
             向かう）。0 より大きくなったら止める。拠点にいるロボットでは、拠点に寄って行く秒 = 着くまでの秒
             なので、従来の「出る期限」と同じ形になる。
          6. due（cea03 の記録が人数を読む）は、ロボットが向かっている満杯前の人、この tick に出した人、
             ロボットが残っておらず出せないが、拠点から出ても間に合わなくなった人（見込みの秒 ≤ 拠点から
             見込んだ場所までの走る秒）。
        cea15 F19（15-9。dispatch.second_robot が真の時だけ。偽なら、下の 7〜10 は何もしない）:
          7. 見込みは 2 箱先まで（predict.forecast の two）。次の箱が最後の端数の箱になる人は、after・goal2 に入る。
          8. 2 で、相手へ向かうロボットを見る時、2 台めの役のロボット（RobotRT.second）を後に見る。その相手に、向かい
             続ける 1 台めがいれば、2 台めも、相手がまだ要る限り向かい続ける（1 人に 2 台まで）。1 台めがいなければ、
             その台が 1 台めになる（役が入れ替わる。要件 (4)(5)）。
          9. 3 で外す時、2 台めを、満杯前の人へ向かう 1 台めより先に外す（相手の見込みの遅い順）。
         10. 5 で、2 台めの候補も同じ形で比べる: 頼む相手は、この tick の頭で 1 台めが向かい続けていて、2 台めが
             いなくて、次の箱が最後の端数の箱になる人。1 台めが、今の箱を受け取った後に荷台に空きを残す
             （箱の数 + 1 < 積載）人は外す（要件 (3)）。余裕 = 次の箱が尽きる見込み − 拠点に寄ってからその場所へ
             着く秒。台は、その場所へいちばん早く着く台。1 台めの候補と 2 台めの候補を合わせて、余裕の小さい順
             （同じ値なら、1 台めの候補・番号の小さい人）に、0 以下なら当てる。2 台めは due に入れない。
        混雑の世界では、2 台めは、その人の通路の入口で待つ（F20。動きは agents._pickup と traffic.second_stand）。
        同じ値の時は、作業者・ロボットとも、番号の小さい方。
        """
        two = second_on(phys)                            # cea15 F19
        mode = full_order_mode(phys)                     # cea15 F14: fifo・nearest・wait_aware（path は pid を通さない）
        ids = list(range(len(w.pickers))) if pids is None else list(pids)
        bots = list(w.robots) if robots is None else list(robots)
        waiting = [i for i in ids if w.pickers[i].phase is P.WAITING]
        full_pids = aged_order(waiting, w.requests) if mode != "pid" else self._full_order(w, waiting)
        fc = {i: predict.forecast(w, phys, i, self._rate(w, phys, i), two) for i in ids   # cea15 F19: two
              if w.pickers[i].phase not in (P.WAITING, P.DONE, P.SELF_TO_DEPOT, P.SELF_RETURN, P.DEPOT_PUSH)
              and w.pickers[i].held_n == 0}                              # cea15 F18: 手元に満杯の箱がある人は、自分で運ぶ。ロボットを出さない
        fc = {i: f for i, f in fc.items() if math.isfinite(f.dt)}                # ロボットが要らない人は外す
        fill = {i: f.dt for i, f in fc.items()}
        goal = {i: f.place for i, f in fc.items()}
        after = {i: f.after[0] for i, f in fc.items() if f.after is not None}     # cea15 F19
        goal2 = {i: f.after[1] for i, f in fc.items() if f.after is not None}     # cea15 F19

        kept: set[int] = set()
        first: dict[int, RobotRT] = {}                   # cea15 F19: 1 台めが向かい続ける相手 → その台
        kept2: dict[int, RobotRT] = {}                   # cea15 F19: 2 台めが向かい続ける相手 → その台
        free: list[RobotRT] = []
        early: list[RobotRT] = []                        # 満杯前の人へ向かっているロボット
        for r in (sorted(bots, key=lambda rr: rr.second) if two else bots):   # cea15 F19: 2 台めの役の台を後に見る（同じ役は番号順）
            if r.phase is R.TO_DEPOT and not _has_room(r, phys):
                continue                                 # 満載で運んでいる。当てない
            s = r.serving
            if r.phase is R.TO_PICKUP and s is not None and s not in kept and (s in fc or s in waiting):
                kept.add(s)
                first[s] = r                             # cea15 F19
                if s in fc:
                    early.append(r)
            elif (two and r.phase is R.TO_PICKUP and s is not None and s in kept and s not in kept2
                  and (s in fc or s in waiting)):        # cea15 F19: 2 台めは、相手がまだ要る限り向かい続ける（要件 (6)）
                kept2[s] = r
            else:
                free.append(r)
        unserved = [i for i in full_pids if i not in kept]
        for r in sorted(kept2.values(), key=lambda rr: -fc[rr.serving].dt if rr.serving in fc else 0.0):
            if len(free) >= len(unserved):               # cea15 F19: 2 台めを先に外す（要件 (3)。相手の見込みの遅い順）
                break
            del kept2[r.serving]
            free.append(r)
        for r in sorted(early, key=lambda rr: -fc[rr.serving].dt):   # 満杯の見込みが遅い相手のロボットから外す
            if len(free) >= len(unserved):
                break
            kept.discard(r.serving)
            free.append(r)
        free.sort(key=lambda rr: next(k for k, b in enumerate(bots) if b is rr))   # 番号順

        def dist(r: RobotRT, pos: Coordinate) -> float:
            return geometry.field_distance(r.pos, pos, w.field.H, w.vehicle_pitch)

        def arrive(r: RobotRT, pos: Coordinate) -> float:   # ロボット r が、場所 pos に着くまでの秒（cea15 F19: 人でなく場所を渡す）
            return remote.ready_in(w, r, phys) + dist(r, pos) / kin.value_or(r.speed, phys.robot.speed)   # cea16-2: 荷役の残りの代わりに、走り出せるまで（1 人 1 台は busy_s）

        def via_depot(r: RobotRT, pos: Coordinate) -> float:   # 拠点に寄って（積んでいれば降ろして）から、そこへ着くまでの秒（同上）
            v = kin.value_or(r.speed, phys.robot.speed)
            unload = transport_choice._unload_s(phys, r, r.bin_count) if r.bin_count > 0 else 0.0
            home = geometry.field_distance(w.field.depot, pos, w.field.H, w.vehicle_pitch)
            return remote.ready_in(w, r, phys) + dist(r, w.field.depot) / v + unload + home / v   # cea16-2

        pool = list(free)
        pairs: list[tuple[int, RobotRT]] = []
        rest = list(unserved)                            # 満杯になった順
        weight = phys.dispatch.wait_aware_dwell_weight if mode == "wait_aware" else 0.0

        def pair_cost(k: int, j: int) -> float:          # 走る秒 − 重み × その箱で待った秒（近い順は重み 0）
            p = w.pickers[rest[k]]
            return dist(pool[j], p.pos) / kin.value_or(pool[j].speed, phys.robot.speed) - weight * p.cur_wait_s

        while pool and rest:                             # 4. 満杯で待つ人
            if mode in ("nearest", "wait_aware"):        # cea15 F14: 値のいちばん小さい（人, ロボット）の組から
                k, j = transport_choice.best_pair(len(rest), len(pool), pair_cost)
            else:                                        # 満杯になった順に、その人にいちばん近いロボット（従来）
                k, j = 0, min(range(len(pool)), key=lambda jj: dist(pool[jj], w.pickers[rest[0]].pos))
            pairs.append((rest.pop(k), pool.pop(j)))
        due = [i for i in fc if i in kept]
        cands = [i for i in fc if i not in kept]
        kappa = getattr(phys.robot, "bin_capacity", 1)
        cands2 = ([i for i in after if i in kept and i not in kept2 and first[i].bin_count + 1 >= kappa]
                  if two else [])                        # cea15 F19: 2 台めを頼める人（要件 (2)(3)）
        seconds: list[tuple[int, RobotRT]] = []
        while pool and (cands or cands2):                # 5. 満杯前の人（余裕の小さい順）。cea15 F19: 2 台めの候補も
            best: tuple[float, int, RobotRT, bool] | None = None
            for i in cands:
                r = min(pool, key=lambda rr: arrive(rr, goal[i]))
                slack = fc[i].dt - via_depot(r, goal[i])
                if best is None or slack < best[0] - EPS:
                    best = (slack, i, r, False)
            for i in cands2:                             # cea15 F19: 次の箱が尽きる見込みと場所で、同じ形
                r = min(pool, key=lambda rr: arrive(rr, goal2[i]))
                slack = after[i] - via_depot(r, goal2[i])
                if best is None or slack < best[0] - EPS:
                    best = (slack, i, r, True)
            if best is None or best[0] > EPS:
                break                                    # どの相手も、拠点に寄ってからで間に合う
            _, i, r, sec = best
            pool = [x for x in pool if x is not r]
            if sec:                                      # cea15 F19
                seconds.append((i, r))
                cands2.remove(i)
            else:
                pairs.append((i, r))
                cands.remove(i)
                due.append(i)
        if not pool:                                     # 6. ロボットが残っていない: 拠点から出ても間に合わない人は、期限が来ている（記録用）
            for i in cands:
                home = geometry.field_distance(w.field.depot, goal[i], w.field.H, w.vehicle_pitch)
                if fc[i].dt - home / phys.robot.speed <= EPS:
                    due.append(i)
        second = list(kept2.values()) + [r for _, r in seconds]               # cea15 F19
        return _Early(pairs, kept, free, fill, goal, due, seconds, second, after, goal2)

    def gate_view(self, w: World, phys: PhysicsParams, t: float) -> transport_choice.View:
        """自分で運ぶかの見積りに渡す、この tick の配車の見え方（cea02 (C)）。

        返すのは、配車がこの tick に相手へ当てられるロボットの番号（番号順）と、満杯前の人が満杯になるまでの
        見込み [s]。見積りは、ここに無いロボットを「今の相手へ向かい続ける」と見る。
        cea15 F19: 2 台めを出す時は、3 つめに、次の箱が最後の端数の箱になる人の、その箱が尽きるまでの見込み [s] を
        足す（2 台めが空く時刻を、見積りが出すのに使う）。出さない時は、今までと同じ 2 つ。
        """
        if second_on(phys):                              # cea15 F19
            e = self._early_plan(w, phys, t)
            return [rid for rid, r in enumerate(w.robots) if any(r is f for f in e.free)], e.fill, e.after
        _top, _kept, free, fill, _due = self._plan(w, phys, t)
        return [rid for rid, r in enumerate(w.robots) if any(r is f for f in free)], fill

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        w.n_due_now = self._match(w, phys, t)                # cea03: 記録のために書き留める（動きは読まない）

    def _match(self, w: World, phys: PhysicsParams, t: float,
               pids: list[int] | None = None, robots: list[RobotRT] | None = None) -> int:
        """配車の後半（cea09 で dispatch から分けた。中身と順は従来の dispatch のまま）: _plan の結果で、相手を
        空いているロボットへ当て、相手のいないロボットを拠点へ戻す。pids・robots は _plan へそのまま渡す。
        返すのは、出る期限が来ている満杯前の人数（cea03 の記録用）。
        """
        depot = w.field.depot
        if early_mode(phys) == "path":                       # cea15: 当てる相手とロボットは、_early_plan が決めてある
            e = self._early_plan(w, phys, t, pids, robots)
            due = e.due
            for pid, r in e.pairs:
                _recall(w, r, pid)
                r.serving, r.phase = pid, R.TO_PICKUP
            for pid, r in e.seconds:                         # cea15 F19: 2 台め
                _recall(w, r, pid)
                r.serving, r.phase = pid, R.TO_PICKUP
                r.n_second += 1                              # 記録
            taken = [r for _, r in e.pairs] + [r for _, r in e.seconds]   # cea15 F19: 2 台めを足した
            free = [r for r in e.free if not any(r is x for x in taken)]
            for r in (w.robots if robots is None else robots):   # 向かうロボットの行き先を、今の見込みに合わせる
                if r.phase is R.TO_PICKUP and r.serving is not None and not any(r is x for x in free):
                    new = any(r is x for x in e.second)          # cea15 F19: 役を書く（1 台めになった台は外れる）
                    if r.second and not new:
                        r.was_second = True                      # cea15 F20 (11b): 2 台めから 1 台めになった
                    r.second = new
                    if r.second:                             # cea15 F19: 次の箱が尽きる場所へ。見込みが外れたら、次の満杯の場所へ（要件 (6)）
                        r.goal = e.goal2.get(r.serving, e.goal.get(r.serving))
                    else:
                        r.goal = e.goal.get(r.serving)       # 満杯で待つ人へ向かうロボットは None（相手の場所へ）
            for r in free:
                r.goal = None
                r.second = False                             # cea15 F19
                r.was_second = False                         # cea15 F20
            top, kept = [], set()
        else:
            top, kept, free, _fill, due = self._plan(w, phys, t, pids, robots)
        for pid in [p for p in top if p not in kept]:        # 残り need を最寄りの空きロボへ（コミット）
            if not free:
                break
            r = min(free, key=lambda rr: geometry.field_distance(
                rr.pos, w.pickers[pid].pos, w.field.H, w.vehicle_pitch))
            free.remove(r)
            _recall(w, r, pid)                               # cea15 F11: 拠点へ向かう途中なら、呼び戻した回数に数える
            r.serving, r.phase = pid, R.TO_PICKUP

        # cea15 F9 (h10): 混雑の世界で、全員・全台を見る時だけ。相手を決め終えた後に、混雑の本体が言う台の
        #   相手を替える（混雑の本体は世界を書かない。書くのはここ）
        if w.traffic is not None and pids is None and robots is None:
            idle = frozenset(rid for rid, r in enumerate(w.robots) if any(r is x for x in free))
            swaps = traffic.hand_over(w, getattr(phys.robot, "bin_capacity", 1),
                                      phys.robot.pickup_radius, idle)
            for rid, pid_new in swaps:
                r = w.robots[rid]
                free = [x for x in free if x is not r]
                r.goal = None                                # 見込んだ場所は、前の相手の物
                if pid_new is None:
                    free.append(r)                           # 相手が外れた: 余った台として、下の 3) が決める
                else:
                    _recall(w, r, pid_new)                   # 拠点へ向かう途中なら、呼び戻した回数に数える
                    if r.second:                             # cea15 F20 §12.4: 相手を得た 2 台めの役の台は、その人の 1 台め
                        r.was_second = r.serving == pid_new  # 同じ人の 1 台めになった時だけ、(11b) の秒に入れる
                        r.second = False
                    r.serving, r.phase = pid_new, R.TO_PICKUP

        # 3) need の無い余剰ロボは depot へ（畑に IDLE で取り残さない）
        for r in free:
            if r.busy_s > EPS and r.carrying_kg > EPS:       # cea02: 交換の途中で、荷台に空きがある
                r.serving, r.phase = None, R.AT_PICKUP       #   交換が済むまで、その場で次の相手を待つ
            elif r.carrying_kg > EPS:                        # cea02: 積んでいれば、その分だけで降ろしに行く
                r.serving, r.phase = None, R.TO_DEPOT
            elif r.pos == depot:
                r.serving, r.phase = None, R.IDLE
            else:
                r.serving, r.phase = None, R.RETURNING
        return len(due)

    def _rate(self, w: World, phys: PhysicsParams, i: int) -> float:
        raise NotImplementedError


class Predictive(_Predictive):
    """旧予測型: 全員を公称平均 rate と見る（個人差を見ない）。公称の p̂ は房の間の歩きを含む速さ（改訂 2）。"""

    def _rate(self, w: World, phys: PhysicsParams, i: int) -> float:
        return kin.pick_rate(phys)


class PredictiveOracle(_Predictive):
    """完全予測型: 各ピッカーの真 rate を既知（上界・参照）。"""

    def _rate(self, w: World, phys: PhysicsParams, i: int) -> float:
        p = w.pickers[i]
        if p.rate_kg_s > 0.0:
            return _fill_rate(w, p.rate_kg_s)        # 改訂 2: 真の摘む速さに房の間の歩きを入れる
        return kin.pick_rate(phys)


class PredictiveAdaptive(_Predictive):
    """履歴推定予測型: 観測した各箱の純収穫秒から rate を推定（無ければ平均）。箱が貯まるほど真値へ。"""

    def _rate(self, w: World, phys: PhysicsParams, i: int) -> float:
        p = w.pickers[i]
        if p.fills:
            # box_kg / 平均充填秒 = 推定した摘む速さ。改訂 2: 房の間の歩きを入れて、満杯の間隔に合わせる
            return _fill_rate(w, w.box_kg / (sum(p.fills) / len(p.fills)))
        return kin.pick_rate(phys)


class RoundRobin:
    """巡回型: depot 距離順の共通ルートを R 台が位相をずらして掃く（cyclic patrolling・需要非依存）。

    DES round_robin と同形。新しい robot 状態は作らず、移動は TO_PICKUP・満杯回収は agents._pickup
    （到着＋WAITING で交換）を再利用。policy は route(_order) と各ロボの位置(_pos) と前進だけを管理：
    満杯 picker は _pickup が回収、満杯でなければ次の picker へ進む、全 picker DONE で park（done() 成立）。
    果房を採る picker は PICKING 中ほぼ静止なので、現在地を狙っても収束する（移動中の数 tick だけ追従）。
    cea15 F24: 相手が入れない区間にいる時は、渡す場所に着いたら「着いた」と見る。箱を持って渡す場所へ歩いている相手
    （STEP_OUT）からは、満杯で待つ相手と同じに、受け取るまで進まない。
    cea15 F24 (c6): 混雑の世界では、摘み終えていない人が残り 1 人なら、その人へ向かう台は 1 台だけ。ほかは拠点で待つ
    （同じ人の横に 2 台が並ぶと、人が次の房へ歩けず、台も離れないので、終わらない）。
    """

    def __init__(self) -> None:
        self._order: list[int] = []       # 巡回ルート＝picker index を depot 距離の昇順
        self._pos: dict[int, int] = {}    # rid → ルート上の現在位置（_order の添字）

    def _depot_d(self, w: World, i: int) -> float:
        return geometry.field_distance(w.pickers[i].pos, w.field.depot, w.field.H, w.vehicle_pitch)

    def _setup(self, w: World) -> None:
        """共通ルートを作り、R 台を depot 距離の累積位相で等間隔に配置（特定個人に固定しない）。"""
        self._order = sorted(range(len(w.pickers)),
                             key=lambda i: (self._depot_d(w, i), i))
        phase, acc = [], 0.0
        for i in self._order:                                  # 位相座標＝depot 距離の累積（単調増加）
            acc += self._depot_d(w, i)
            phase.append(acc)
        total, rn = acc, len(w.robots)
        for rid in range(rn):
            start = bisect.bisect_left(
                phase, rid * total / rn) if total > 0.0 else 0
            self._pos[rid] = min(start, len(self._order) - 1)
            self._assign(w, rid, self._order[self._pos[rid]])

    def _assign(self, w: World, rid: int, pid: int) -> None:
        w.robots[rid].serving, w.robots[rid].phase = pid, R.TO_PICKUP

    def _advance(self, w: World, rid: int) -> None:
        """ルートの次の「未完了」picker へ循環前進（全 DONE なら park＝done() 成立）。"""
        n = len(self._order)
        for _ in range(n):
            self._pos[rid] = (self._pos[rid] + 1) % n
            pid = self._order[self._pos[rid]]
            if w.pickers[pid].phase is not P.DONE:
                self._assign(w, rid, pid)
                return
        # 全 picker DONE → park
        w.robots[rid].serving, w.robots[rid].phase = None, R.IDLE

    def _one_car_for_the_last(self, w: World, before: list[int | None]) -> None:
        """残りが 1 人なら、その人へ向かう台を 1 台だけ残す（cea15 F24 (c6)）。before = この tick の配車の前の担当。

        前から向かっていた台を先に、次に道のりの近い台、同じなら番号の若い台を残す。ほかは拠点へ（空なので RETURNING）。
        """
        left = [i for i, p in enumerate(w.pickers) if p.phase is not P.DONE]
        if len(left) != 1:
            return
        pid, H, vp = left[0], w.field.H, w.vehicle_pitch
        cars = [rid for rid, r in enumerate(w.robots) if r.phase is R.TO_PICKUP and r.serving == pid]
        at = geometry.handover(w.pickers[pid].pos, H, vp)
        cars.sort(key=lambda rid: (before[rid] != pid, geometry.field_distance(w.robots[rid].pos, at, H, vp), rid))
        for rid in cars[1:]:
            r = w.robots[rid]
            r.serving, r.phase = None, R.IDLE if r.pos == w.field.depot else R.RETURNING

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        before = [r.serving for r in w.robots]
        if not self._order:
            # 初回のみ（policy に setup フックが無いため lazy）
            self._setup(w)
        # _pickup の停止距離と一致（着判定の単一基準）
        radius = phys.robot.pickup_radius
        for rid, r in enumerate(w.robots):
            if r.phase is R.IDLE and r.serving is None:        # 荷下ろし後＝次の picker へ
                self._advance(w, rid)
            elif r.phase is R.TO_PICKUP and r.serving is not None:
                p = w.pickers[r.serving]
                H, vp = w.field.H, w.vehicle_pitch
                at = geometry.handover(agents.stay_pos(w, r.serving), H, vp)   # cea15 F24: 台が入れる所なら、相手のいる所のまま。cea15 F27: 拠点を動かしに行った相手は、元の場所
                if (p.phase not in (P.WAITING, P.STEP_OUT)
                        and geometry.field_distance(r.pos, at, H, vp) <= radius + EPS):
                    # 訪問先（人手前 radius）に着いたが満杯でない → 次へ（満杯は _pickup が回収）
                    was = r.serving
                    self._advance(w, rid)
                    if w.traffic is not None and r.serving != was:     # cea15 F29 (1): 受け取らずに、次の人へ離れる
                        traffic.passed(w, rid, was)
        if w.traffic is not None:
            self._one_car_for_the_last(w, before)


class SelfTransport:
    """自己運搬: 全箱を作業者が自分で depot へ運ぶ（ロボ不使用・下限基準）。"""

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        for pid, p in enumerate(w.pickers):
            if p.phase is P.WAITING:                       # 満杯は常に自己運搬（cea15 F18: 2 箱持つ人は、手元に置いて次の箱を摘む）
                agents.self_carry(w, pid, phys)


class Handcart:
    """手押し運搬車（cea18）: 配車は何もしない。満杯の運搬車は、組の押す人が拠点へ押して行く（sim_rt.handcart）。"""

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        return


class Haul:
    """人が運転する乗り物（cea14）: 毎 tick、満杯の人を運び出させ、乗り物の用を決める（中身は sim_rt.haul.dispatch）。"""

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        haul.dispatch(w, phys, t)


def _unclaimed_ground(w: World) -> list[GroundCrate]:
    """どのロボットも向かっていない畝の箱（置かれた順。cea07）。"""
    claimed = {r.target.cid for r in w.robots if r.target is not None}
    return [c for c in w.ground if c.cid not in claimed]


class GroundOldest:
    """置き運用（cea07）: 作業者は満杯の箱をその場に置いて収穫を続け、ロボットが置かれた順に集める。

    毎 tick、(1) 満杯で待つ作業者を全員「置いて続ける」に切り替える（agents.start_drop。満杯になった順）。
    (2) ロボットが向かっていない畝の箱を、置かれた順に、空いているロボット（拠点にいる、または積んだ直後で荷台に
    空きがある。cea15 F11: 荷台に空きを残して拠点へ向かう途中も含む。cea10: 動いた拠点へ空で向かっている途中も含む）のうち最も早く着けるものへ当てる。着ける時刻は、積み降ろしの残り（busy_s）＋ 箱の手前までを走る
    時間で比べる（拠点で降ろしている途中のロボットより、隣で待機しているロボットが先になる）。
    cea15 F14: dispatch.full_order が nearest なら、積み始められるまでの秒がいちばん小さい（箱, ロボット）の組から、
    wait_aware なら、積み始められるまでの秒 − 重み × 置かれてからの秒 がいちばん小さい組から当てる。1 つの箱に 1 台。
    当てた後は付け替えない。作業者は待たず、自分では運ばない。箱へ行って積む動きは agents._collect、満載か
    次の箱が無ければ拠点へ戻るのは 02 の巡回と同じ。
    """

    @staticmethod
    def _eta(w: World, phys: PhysicsParams, r: RobotRT, c: GroundCrate) -> float:
        """ロボット r が箱 c を積み始められるまでの秒（積み降ろしの残り ＋ 箱の手前 pickup_radius までを走る時間）。"""
        dist = geometry.field_distance(r.pos, c.pos, w.field.H, w.vehicle_pitch)
        return r.busy_s + max(0.0, dist - phys.robot.pickup_radius) / kin.value_or(r.speed, phys.robot.speed)

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        w.fresh.clear()                                     # この tick に置かれた箱だけを入れ直す
        full = [pid for pid, p in enumerate(w.pickers) if p.phase is P.WAITING]
        for pid in sorted(full, key=lambda i: -w.pickers[i].wait_tick_s):   # 満杯になった順（同時は番号順）
            agents.start_drop(w, pid, phys)
        free = _free(w, phys)
        crates = _unclaimed_ground(w)                       # 置かれた順
        mode = full_order_mode(phys)
        weight = phys.dispatch.wait_aware_dwell_weight if mode == "wait_aware" else 0.0

        def pair_cost(k: int, j: int) -> float:             # 積み始められるまでの秒 − 重み × 置かれてからの秒
            return self._eta(w, phys, free[j], crates[k]) - weight * (t - crates[k].t_put)

        while free and crates:
            if mode in ("nearest", "wait_aware"):           # cea15 F14: 値のいちばん小さい（箱, ロボット）の組から
                k, j = transport_choice.best_pair(len(crates), len(free), pair_cost)
            else:                                           # 置かれた順に、最も早く着ける空きロボット（従来。同じなら番号の若い方）
                k, j = 0, min(range(len(free)), key=lambda i: self._eta(w, phys, free[i], crates[0]))
            c, r = crates.pop(k), free.pop(j)
            _recall(w, r)                                   # cea15 F11: 拠点へ向かう途中なら、呼び戻した回数に数える
            r.target, r.phase = c, R.TO_PICKUP


class ZonePredictiveAdaptive(PredictiveAdaptive):
    """区域固定（cea09）: 作業者を番号の連続した組に分け（World.groups）、組 g をロボット g の 1 台だけが受け持つ。

    組の中の決まりは History（predictive_adaptive）と同じで、_match を組ごとに、その組の作業者とその 1 台で呼ぶ。
    ロボットはほかの組の人へ行かず、組の人をほかのロボットは回らない。作業者が摘む単位も組ごとに分かれる
    （World.board の owner。runner が grouped を見て作る）。台数が 1 台なら組は 1 つで、predictive_adaptive と
    同じ動きになる。
    cea15 F27: 手伝いありでは、自分の区域を終えた人が、ほかの区域へ移る（agents._claim_unit・_claim_or_finish が
    World.groups を書き替える）。移った人は、移った先の組のロボットだけが回る（ここは、毎 tick、今の組を見る）。
    """

    grouped = True                                       # runner が、区域つきの世界（World.groups・board.owner）を作る印

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        if len(w.groups) != len(w.pickers):
            raise ValueError("区域固定の配車は、区域つきの世界（runner.build_world の grouped=True）で使う")
        n_due = 0
        for g, r in enumerate(w.robots):
            pids = [i for i, z in enumerate(w.groups) if z == g]
            n_due += self._match(w, phys, t, pids, [r])
        w.n_due_now = n_due                              # cea03 の記録: 出る期限が来ている満杯前の人数（全部の組の合計）


class Follow:
    """追従 F1（cea09）: 1 人に 1 台が初めから付く（ロボット i が作業者 i）。台数は人数と同じ。

    作業者は、付いているロボットの上の箱に房を入れる。毎 tick、作業者 i とロボット i について次を行う。
    (1) 作業者が箱（満杯か、最後の端数）を持って止まっていて、ロボットがそばに付いていれば、荷台に載せる
        （agents.start_load。0 秒）。満載か最後の箱なら、ロボットは拠点へ出る。作業者は、満載で出たロボットが
        戻るまで、箱を持たずに待つ（F1）。F2 は、ロボットが付いていなければ箱を畝に置く。ただし、戻って来る
        ロボットが、箱を置く時間より早く着くなら、置かない（_load_on_return）。ロボットに「着いたら載せる」の印
        （load_on_return）を書き、着いた時に agents._escort が荷台に載せる。
    (2) ロボットの行き先を決める。付いていれば付いたまま。相手が終えていれば離れる。離れているロボットは、
        相手が畝に置いた箱があれば古い順に積みに行き（F2 だけ。agents._collect）、無ければ相手のそばへ戻る
        （agents._escort）。相手が終えていれば、積んでいる分を拠点へ運び、運ぶ物が無ければ拠点で待つ。
    ロボットの serving は使わない（相手は mate）。混雑の世界（cea15 F22）だけは、混雑の本体が読む serving・goal も書く。
    ほかの人の箱と、ほかの人のロボットは見ない。
    cea15 F24: 通れない所のある世界では、付いているかを、毎 tick 決め直す（agents.by_mate）。入れない区間で箱ができた人は、
    早く手放せる側の渡す場所へ運ぶ（_side）。F1 でも、台が付いていない時に、渡す場所で箱を持って待つ事がある。戻って来る
    台に「着いたら載せる」の印を書く（満載になったら、相手は台が戻るまで待つ。wait_return）。
    cea15 F27: 拠点を動かす世界では、台は初めに拠点にいて、台の速さで相手の所へ行き、着いてから付く。相手が拠点を動かしに行って
    いる間は、付いて行かず、相手が呼ばれた時にいた所で待つ（agents.mate_spot）。
    """

    drop_when_away = False                               # F2 は True: ロボットがいない間は、満杯の箱を畝に置いて続ける

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        if len(w.robots) != len(w.pickers):
            raise ValueError(f"追従は、台数 = 人数で使う: {len(w.robots)} 台・{len(w.pickers)} 人")
        w.fresh.clear()                                  # この tick に置かれた箱だけを入れ直す（GroundOldest と同じ）
        kappa = getattr(phys.robot, "bin_capacity", 1)
        depot = w.field.depot
        gated = bool(getattr(w.vehicle_pitch, "blocks", ()))   # cea15 F24: 台の道に、通れない所があるか
        for i, (p, r) in enumerate(zip(w.pickers, w.robots)):
            if r.mate is None:                           # 最初の tick: 初めから付く（初めから終えている人には付かない）
                r.mate, r.attached = i, p.phase is not P.DONE
                if w.depot_run is not None and not agents.beside(w, i, phys):
                    r.attached = False                   # cea15 F27: 拠点が隅に無い。拠点から、台の速さで相手の所へ行く
                if r.attached:
                    r.phase = R.TO_PICKUP                # 付いて動く相にする（この tick に箱を載せて出る時も _escort が動かす）
            if gated:                                    # cea15 F24
                if p.undecided:
                    agents.start_step_out(w, i, self._side(w, phys, i))
                r.attached = agents.by_mate(w, i, phys)
            if p.phase is P.WAITING and p.crate_kg > EPS:    # 箱（満杯か、最後の端数）を持って止まっている
                if r.attached and (w.traffic is None or agents.beside(w, i, phys)):   # cea15 F22 (b3): 今も 2 m の中
                    agents.start_load(w, i, i, phys, wait_for_return=not self.drop_when_away)
                    if w.traffic is not None or gated:   # cea15 F24: 混雑なしでも、着く前に付いていると決まる事がある
                        r.load_on_return = False         # cea15 F22: もう載せた。印を残すと、次に戻った時に、摘んでいる箱を載せてしまう
                        r.wait_return = False            # cea15 F24
                elif self.drop_when_away:
                    r.load_on_return = self._load_on_return(w, phys, t, i, kappa)   # F2: すぐ戻り着くなら、置かずに載せる
                    if not r.load_on_return:
                        agents.start_drop(w, i, phys)    # F2: ロボットがいない。畝に置いて続ける（07 と同じ動き）
                elif gated or w.depot_run is not None:   # cea15 F27: 拠点を動かす世界でも、初めの台が着く前に箱ができる事がある
                    r.load_on_return = r.wait_return = True   # cea15 F24: F1。渡す場所で箱を持って待つ。着いた時に載せる
            if r.leave_s is not None or r.phase is R.TO_DEPOT or r.target is not None:
                continue                                 # 拠点へ出る・運んでいる・畝の箱へ向かっている
            if r.attached and p.phase is not P.DONE:
                r.phase = R.TO_PICKUP                    # 付いて動く（agents._escort）
                continue
            r.attached = False                           # 相手が終えていれば離れる
            mine = [c for c in w.ground if c.pid == i]   # 相手が畝に置いた箱（置かれた順）
            if mine and r.bin_count < kappa:
                r.target, r.phase = mine[0], R.TO_PICKUP     # 古い順に積む（agents._collect）
            elif p.phase is not P.DONE:
                r.phase = R.TO_PICKUP                    # 相手のそばへ戻る（agents._escort）
            elif r.carrying_kg > EPS:
                r.phase = R.TO_DEPOT                     # 相手は終えた。積んでいる分を拠点へ運ぶ
            elif r.pos == depot:
                r.phase = R.IDLE                         # 運ぶ物が無い。拠点で待つ
            else:
                r.phase = R.RETURNING                    # 運ぶ物が無い。空で拠点へ戻る
        if w.traffic is not None:                        # cea15 F22 (b1)(b2)(b4): 混雑の本体と見張りが読む「向かう相手」
            for i, (p, r) in enumerate(zip(w.pickers, w.robots)):
                go = r.phase is R.TO_PICKUP and r.target is None and p.phase is not P.DONE
                r.serving = i if go else None            # 相手のそばへ向かう・付いている間だけ（畝の箱・拠点へは None）
                # 待つ所の素: 相手の戻る先（道を空けている間は、歩く前の所。cea15 F24: 台が入れなければ、渡す場所）
                r.goal = agents.mate_spot(w, i) if go else None

    def _side(self, w: World, phys: PhysicsParams, i: int) -> Coordinate:
        """入れない区間で箱ができた人 i が、箱を運ぶ渡す場所（cea15 F24）。2 つの候補のうち、箱を早く手放せる側。

        手放すまでの秒 = max(箱を持って歩く秒, 台 i がそこの手前に着く秒)。F2 は、台が遅ければ置けるので、歩く秒 ＋ 置く
        時間 までにする。相手のそばへ向かっていない台（拠点へ運んでいる・畝の箱へ向かう・満載・先に積む畝の箱がある。
        _load_on_return と同じ条件）は、着かないと見る。着く秒は、荷役の残り ＋ 道のり ÷ 速さ（混雑で失う秒は入れない）。
        同じ秒なら、近い側。
        """
        p, r = w.pickers[i], w.robots[i]
        H, vp = w.field.H, w.vehicle_pitch
        speed, radius = kin.value_or(r.speed, phys.robot.speed), phys.robot.pickup_radius
        away = (r.phase is R.TO_DEPOT or r.target is not None or any(c.pid == i for c in w.ground)
                or r.bin_count >= getattr(phys.robot, "bin_capacity", 1))
        best: tuple[float, Coordinate] | None = None
        for hand in geometry.handovers(p.pos, H, vp):    # 近い側から
            walk = geometry.field_distance(p.pos, hand, H, w.lane_pitch) / kin.carry_speed(phys)
            run = max(0.0, geometry.field_distance(r.pos, hand, H, vp) - radius) / speed
            s = max(walk, math.inf if away else r.busy_s + run)
            if self.drop_when_away:
                s = min(s, walk + phys.picker.drop_time)
            if best is None or s < best[0] - EPS:
                best = (s, hand)
        assert best is not None
        return best[1]

    @staticmethod
    def _load_on_return(w: World, phys: PhysicsParams, t: float, i: int, kappa: int) -> bool:
        """F2: 付いていないロボット i の相手が箱を持って止まっている時、箱を置かずに、戻り着くロボットに載せるか。

        配車は、作業者が動いた後・ロボットが動く前に走る。だから r.attached は、前の tick の終わりの姿である。
        真を返すのは、ロボットが相手のそばへ戻る所で、箱ができてからロボットが着くまでの秒が、箱を置く時間
        （picker.drop_time）より短い時である。ロボットが先に着く（その秒が 0 以下）なら、箱ができた時刻に載る。
        後に着くなら、作業者は箱を持って待ち、着いた時刻に載る（置いて手を止めるより早い）。載せるのは、着いた時の
        agents._escort である（呼び手が、ロボットに印 load_on_return を書く）。
        偽（置く）を返すのは: ロボットが相手のそばへ向かわない（拠点へ出る・運んでいる・畝の箱へ向かっている・相手が
        畝に置いた箱を先に積みに行く）、荷台に空きが無い、相手がこの tick に前の箱を置き終えたばかり（同じ tick に
        2 箱目を手放すと、箱ごとの記録が 1 件欠ける）、ロボットが着くまでの待ちが、置く時間以上。
        待つと決めた後の tick（箱が前の tick からできている）は、印のままにする（待ち続ける）。箱が tick の終わり
        ちょうどにできた時だけは、次の tick にもう一度比べる（同じ答えになる）。
        着くまでの秒は agents.escort_eta（荷役の残り ＋ 手前まで走る秒。ロボットの動きと同じ数え方）。
        箱ができた時刻は、tick の終わりの wait_tick_s 秒前。刻みは w.tick_end − t で出す。
        """
        p, r = w.pickers[i], w.robots[i]
        if r.leave_s is not None or r.phase is R.TO_DEPOT or r.target is not None:
            return False                                 # 相手のそばへは向かわない（下の continue と同じ条件）
        if r.bin_count >= kappa or any(c.pid == i for c in w.ground):
            return False                                 # 荷台に空きが無い／相手が畝に置いた箱を、先に積みに行く
        if p.cur_wait_s > p.wait_tick_s + EPS:
            if (w.traffic is not None and r.load_on_return
                    and p.cur_wait_s >= phys.picker.drop_time - EPS):
                return False                             # cea15 F22 (b7): 台が止められて、待ちが置く時間に届いた
            return r.load_on_return                      # 前の tick に決めたまま（待つと決めていれば、待ち続ける）
        if r.bin_log and r.bin_log[-1][1] + phys.picker.drop_time > t + EPS:
            return False                                 # 相手は、この tick に前の箱を置き終えたばかり（荷台の畝の箱のうち、最後に積んだ箱がそれ）
        wait = agents.escort_eta(w, i, phys) + p.wait_tick_s - (w.tick_end - t)   # 箱ができてから、着くまでの秒
        return wait < phys.picker.drop_time


class FollowDrop(Follow):
    """追従 F2（cea09）: F1 と同じ。違いは、ロボットが拠点へ行っている間、作業者が待たずに、満杯の箱を畝に置いて
    手元の予備の空箱で続けること（置く動きは 07 の agents.start_drop）。戻ったロボットは、相手が置いた箱を古い順に
    積んでから、相手のそばに付く。箱ができた時に、戻って来るロボットが、箱を置く時間（drop_time）より早く着くなら、
    箱は置かない。ロボットが先に着いていれば箱ができた時刻に、後なら着いた時刻に、荷台に載せる
    （Follow._load_on_return と、ロボットの印 load_on_return）。その間、作業者は箱を持って待つ。
    """

    drop_when_away = True


class WaitAwareReject(WaitAware):
    """wait_aware ＋ reject: 自分で運ぶ方が速い満杯箱だけ自己運搬、残りは wait_aware でロボへ。"""

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        transport_choice.apply_reject_gate(w, phys)        # reject 前パス（単一ソース）
        super().dispatch(w, phys, t)                       # 残りの満杯は wait_aware で空きロボへ


class OracleReject(PredictiveOracle):
    """完全予測 ＋ reject（方式10・H15）: 低 ρ は予測の先回り、過負荷×狭域は自己運搬の並列で取りこぼさない。

    合成のみ＝reject 前パス（transport_choice）＋ oracle 配車（PredictiveOracle を継承・rate 推定も配車本体も
    再実装しない）。前パスで満杯箱の一部が SELF_* へ抜けるが、_Predictive の cand は SELF_* を除外済み（§2.1）
    ＝自己運搬中の picker を幻の need として拾わない。
    """

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        # WaitAwareReject と同じ前パス（単一ソース）。cea02 (C): 先読みの見積りには、この tick の配車の見え方を渡す
        transport_choice.apply_reject_gate(w, phys, view=lambda: self.gate_view(w, phys, t))
        super().dispatch(w, phys, t)                       # 残り need を真 rate 予測で先発配車


class PredictiveOracleAging(PredictiveOracle):
    """完全予測＋aging 優先: 飽和時は最古の満杯から捌く（exp008 設計書01・scis R2(i) の反証実験）。

    rate は oracle を継承＝predictive_oracle との差は full_pids の順序**だけ**（優先順位単独の効果を測る）。
    順序の情報源は w.requests の発生順（Fifo と同じ・新しい状態を作らない）。
    """

    def _full_order(self, w: World, full_pids: list[int]) -> list[int]:
        return aged_order(full_pids, w.requests)


class PredictiveAdaptiveReject(PredictiveAdaptive):
    """履歴推定＋reject: predictive_oracle_reject（=oracle_reject）の配備可能版（真値→観測履歴）。

    gate 判定は充填速度を使わない（transport_choice＝距離・速度・行列のみ）ので、oracle 版との差は
    配車タイミングの質だけから生じる。u=0 では推定が真値に一致＝oracle_reject と厳密一致（設計書01 T4）。
    """

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        # OracleReject と同じ前パス（単一ソース）。cea02 (C): 先読みの見積りには、この tick の配車の見え方を渡す
        transport_choice.apply_reject_gate(w, phys, view=lambda: self.gate_view(w, phys, t))
        super().dispatch(w, phys, t)


class PredictiveOracleAgingReject(PredictiveOracleAging):
    """完全予測＋aging＋reject: 「裾は aging・容量は gate」の役割分担の完成形候補（設計書01）。"""

    def dispatch(self, w: World, phys: PhysicsParams, t: float) -> None:
        transport_choice.apply_reject_gate(w, phys, view=lambda: self.gate_view(w, phys, t))   # cea02 (C)
        super().dispatch(w, phys, t)


# 方式名 → sim_rt policy（DES の get_dispatcher と同一名）。reactive 3 ＋ 予測 3 ＋ 巡回 1 ＋ picker 2 ＋ reject 2 ＝10方式。
# exp008 追加分（sim_rt 専用・設計書 projects/exp008/01）: aging/adaptive-reject/aging-reject の 3 方式＋
#   命名規約 predictive_<推定器>[_aging][_reject] に沿う別名 predictive_oracle_reject（=oracle_reject・同一クラス。
#   旧キーは exp005〜007 の config/結果参照を壊さないため併存）。
_POLICIES = {
    "fifo": Fifo,
    "nearest_neighbor": Nearest,
    "wait_aware": WaitAware,
    "predictive": Predictive,
    "predictive_oracle": PredictiveOracle,
    "predictive_adaptive": PredictiveAdaptive,
    "round_robin": RoundRobin,
    "self_transport": SelfTransport,
    "wait_aware_reject": WaitAwareReject,
    "oracle_reject": OracleReject,
    "predictive_oracle_reject": OracleReject,              # 別名（命名整理・同一クラス）
    "predictive_nominal": Predictive,                      # 別名（命名整理＝固定の公称速度を既知とする方式。旧キー併存）
    "predictive_oracle_aging": PredictiveOracleAging,
    "predictive_adaptive_reject": PredictiveAdaptiveReject,
    "predictive_oracle_aging_reject": PredictiveOracleAgingReject,
    "ground_oldest": GroundOldest,                         # cea07: 置き運用（畝に置き、置かれた順に集める）
    "zone_predictive_adaptive": ZonePredictiveAdaptive,    # cea09: 区域固定（組ごとに 1 台。組の中は History）
    "follow_f1": Follow,                                   # cea09: 追従 F1（ロボットが拠点へ行っている間は待つ）
    "follow_f2": FollowDrop,                               # cea09: 追従 F2（その間は畝に置いて続ける）
    "handcart": Handcart,                                  # cea18: 手押し運搬車（組で 1 台。押す人が拠点へ往復する）
    "haul": Haul,                                          # cea14: 人が運転する乗り物（1 台。運転する人が 1 人）
}


def get_policy(name: str) -> Policy:
    """方式名から sim_rt policy を生成する。未対応の方式は明示エラー（10方式すべて対応済み）。"""
    try:
        return _POLICIES[name]()
    except KeyError:
        raise ValueError(f"sim_rt 未対応の方式: {name!r}（対応: {list(_POLICIES)}）")
