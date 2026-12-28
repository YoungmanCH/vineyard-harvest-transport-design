"""終盤の手伝い（cea12）。計画は CEA/experiments/projects/12-help-harvest/plan.md。

世界を読んで手伝う相手の候補（domain.helping.Candidate）を作り、domain.helping.choose で相手と分け目を決め、
2 人の列（seq）を差し替える。相手の列は分け目の手前までに縮め、手伝う人の列は分け目から末尾までを逆順に
並べたものにする。房は 2 つの列のどちらか一方にだけ入るので、二重に摘むことも、取りこぼすことも無い。
手伝う人は、今の箱を持ったまま歩いて移る（単位を移る時と同じ）。

呼ぶのは agents._claim_or_finish だけで、台帳に空いた単位が無い時に呼ぶ。手伝いなし（picker.help.enabled が偽。
既定）では呼ばれない。使えない組み合わせは check が止める（runner が、世界を組んだ後に呼ぶ）。
cea15 F27: 担当を固定した世界（収穫の単位を持たない）・拠点を動かす世界・ほかの配車・人数が単位より多い時にも使える。
担当を固定した世界では、自分の担当を終えた人が、相手の担当の残りを末尾から受け持つ（列は、複数の畝にまたがる）。
cea15 F15: 配車の満杯の見込み（predict.forecast）も、同じ決め方（plan_help）で手伝い先を見込む。見込みは、手伝う人の
場所と、選ぶ時刻をずらして呼ぶ（candidates の pos・after_s）。状態は変えない。
"""
from __future__ import annotations

import math

from ..domain import geometry
from ..domain.helping import Candidate, choose
from ..domain.models.bunch import Bunch
from ..domain.models.field import Coordinate
from ..domain.ports import PhysicsParams
from . import kinematics as kin
from .state import HelpEvent, P, PickerRT, World

_TOL = 1e-9                     # 房の質量を比べる時の許す誤差（domain.helping と同じ値）


def enabled(phys: PhysicsParams) -> bool:
    """手伝いありか（picker.help.enabled）。help を持たない物理（テストの SimpleNamespace）は、手伝いなし。"""
    h = getattr(phys.picker, "help", None)
    return bool(h is not None and h.enabled)


def may_help(w: World, pid: int, phys: PhysicsParams) -> bool:
    """作業者 pid が、これから手伝いに移れるか（cea15 F27 で名前を付けた）: 手伝いありで、最後の箱をまだ出していない（W-12）。"""
    return enabled(phys) and not w.pickers[pid].last_box_out


def check(w: World, phys: PhysicsParams, policy: object, *, recording: bool = False) -> None:
    """手伝いありで使える実行か（runner が、世界を組んだ後に呼ぶ）。手伝いなしでは何も見ない。
    cea15 F27: 止めるのは、果房の記録だけ（配車・割当・拠点の置き方・人数では、止めない）。"""
    if enabled(phys) and recording:
        raise ValueError("手伝いありの実行は、果房の記録（動画・軌跡）に対応していない")


def _phase(w: World, q: PickerRT) -> P:
    """q の相。拠点を動かしに行っている間は、呼ばれた時の相（戻った後に、そこから続ける。cea15 F27）。"""
    return w.depot_run.resume if q.phase is P.DEPOT_PUSH else q.phase


def _rate(w: World, p: PickerRT, phys: PhysicsParams) -> float:
    """進む速さ [kg/s]: 摘む速さに、房の間の歩き（w.walk_s_per_kg）を入れたもの。配車の満杯の見込み
    （policy._fill_rate）と同じ式。摘む速さは agents._pick と同じ取り方。"""
    r = p.rate_kg_s if p.rate_kg_s > 0.0 else kin.pick_rate(phys)
    return r / (1.0 + r * w.walk_s_per_kg)


def _masses(q: PickerRT, phase: P | None = None) -> tuple[float, ...]:
    """q の残りの房の質量 [kg]（今の房の残りを先頭に、摘む順）。今の房へ歩いている間は、その房の全量。
    phase は q の相（_phase の値。渡さなければ q.phase）。"""
    if q.i >= len(q.seq):
        return ()
    head = q.seq[q.i].mass if (q.phase if phase is None else phase) is P.MOVING else max(q.pick_left, 0.0)
    return (head,) + tuple(b.mass for b in q.seq[q.i + 1:])


def _remaining(w: World, q: PickerRT, phys: PhysicsParams, after_s: float = 0.0) -> tuple[int, tuple[float, ...]]:
    """q の残りの房の、列の添字の始まりと、質量 [kg]（摘む順）。

    after_s が 0（既定）なら、今の残り（添字は q.i、質量は _masses と同じ）。
    after_s > 0 は見込み用（cea15 F15）: 今から after_s 秒、今の進む速さ（_rate）で摘み進んだ後の残り。先頭の房から
    順に減らし、摘み終えた房の数だけ、添字を進める。箱の受け渡し・待ちで手が止まる時間は入れない。
    """
    ms = list(_masses(q, _phase(w, q)))
    start = q.i
    if after_s > 0.0:
        kg = _rate(w, q, phys) * after_s
        while ms and kg >= ms[0] - _TOL:
            kg -= ms.pop(0)
            start += 1
        if ms:
            ms[0] -= max(kg, 0.0)
    return start, tuple(ms)


def _working(q: PickerRT) -> bool:
    """摘む房がまだ列に残っているか。"""
    return q.phase is not P.DONE and q.i < len(q.seq)


def _meet_s(w: World, k: int, phys: PhysicsParams) -> float:
    """k の残りの末尾へ、反対側から摘んで来る人（組の相手）が着くまでの時間 [s]。いなければ inf。

    組の相手が今も k を相手にしていて、2 人とも摘む房が残っている時だけ数える。相手が自分の分を終えて次へ
    移った（組を書き換えた）か、終わったなら、k の残りは片側だけから摘まれている。
    時間は、相手が今の房へ歩く残り ＋ 相手の残りの質量 ÷ 進む速さ（箱の受け渡しで手が止まる時間は入れない）。
    cea15 F27: 相手が拠点を動かしに行っている間は、呼ばれた時の場所と相から数える（動かしている時間は入れない）。
    """
    j = w.help_partner.get(k)
    if j is None or w.help_partner.get(j) != k:
        return math.inf
    q = w.pickers[j]
    if not (_working(w.pickers[k]) and _working(q)):
        return math.inf
    walk, phase = 0.0, _phase(w, q)
    if phase is P.MOVING:
        b = q.seq[q.i]
        at = w.depot_run.home if q.phase is P.DEPOT_PUSH else q.pos
        walk = geometry.field_distance(at, (b.x, b.y), w.field.H, w.lane_pitch) / phys.picker.walk_speed_mean
    return walk + sum(_masses(q, phase)) / _rate(w, q, phys)


def _min_share(w: World, phys: PhysicsParams) -> float:
    """取り分の下限 [kg]: min_share_kg と、株 min_share_vines 本分の量の、大きい方。"""
    h = phys.picker.help
    return max(h.min_share_kg, h.min_share_vines * w.vine_kg)


def candidates(w: World, pid: int, phys: PhysicsParams, pos: Coordinate | None = None,
               after_s: float = 0.0) -> list[Candidate]:
    """手伝う人 pid から見た候補: 自分以外で、終わっていなくて、残りの房が 2 つ以上ある人。

    pos・after_s は見込み用（cea15 F15。既定は、今いる場所・今の残り＝従来と同じ）: 手伝う人が pos にいて、今から
    after_s 秒後に決めるとして候補を作る。ほかの人の残りは、その間、今の進む速さで摘み進んだ後の残り（_remaining）。
    反対側から摘んで来る人が着くまでの時間も after_s だけ減らし、もう着いていれば、来ないと見る（inf）。
    pos を渡した時（見込み）、反対側から来る人が pid 自身なら、来ないと見る（その時には、自分の分を摘み終えている）。
    """
    h = w.pickers[pid]
    at = h.pos if pos is None else pos
    out: list[Candidate] = []
    for k, q in enumerate(w.pickers):
        if k == pid or q.phase is P.DONE:
            continue
        _start, ms = _remaining(w, q, phys, after_s)
        if len(ms) < 2:
            continue
        tail = q.seq[-1]
        d = geometry.field_distance(at, (tail.x, tail.y), w.field.H, w.lane_pitch)
        meet = _meet_s(w, k, phys)
        if pos is not None and w.help_partner.get(k) == pid:
            meet = math.inf                          # 見込み: 反対側から来るのは、その時には摘み終えている自分。来ない
        elif after_s > 0.0:
            meet = meet - after_s if meet > after_s else math.inf
        out.append(Candidate(pid=k, masses=ms, rate_kg_s=_rate(w, q, phys),
                             walk_s=d / phys.picker.walk_speed_mean, meet_s=meet))
    return out


def plan_help(w: World, pid: int, phys: PhysicsParams, pos: Coordinate | None = None,
              after_s: float = 0.0) -> tuple[int, int] | None:
    """手伝う相手と、相手の列の分け目（列の添字）。手伝える相手がいなければ None。状態は変えない。

    try_help（実際の手伝い）と、predict.forecast（配車の満杯の見込み。cea15 F15）が、同じ決め方で呼ぶ。
    pos・after_s は candidates と同じ（見込みだけが渡す）。
    """
    h = w.pickers[pid]
    got = choose(candidates(w, pid, phys, pos, after_s), _rate(w, h, phys), _min_share(w, phys),
                 phys.picker.help.min_pick_to_walk)
    if got is None:
        return None
    k, j = got
    return k, _remaining(w, w.pickers[k], phys, after_s)[0] + j


def row_way(seq: tuple[Bunch, ...], i: int) -> float:
    """列 seq の i 番目の房の所を、畝に沿って摘み進む向き（y の +1 か −1）。同じ畝（同じ x の続き）で、次の、y の違う房への
    向き。次が無ければ、前の房からの向き。同じ畝に y の違う房が無ければ 0（cea15 F27。担当を固定した世界の列は、複数の
    畝にまたがり、畝ごとに向きが変わる）。"""
    x, y = seq[i].x, seq[i].y
    for step in (1, -1):
        k = i + step
        while 0 <= k < len(seq) and seq[k].x == x:
            if abs(seq[k].y - y) > _TOL:
                return math.copysign(1.0, (seq[k].y - y) * step)
            k += step
    return 0.0


def try_help(w: World, pid: int, phys: PhysicsParams) -> bool:
    """手伝う相手がいれば、2 人の列を差し替えて True（手伝う人は、相手の残りの末尾へ歩き出す）。
    いなければ、何も変えずに False。"""
    h = w.pickers[pid]
    got = plan_help(w, pid, phys)
    if got is None:
        return False
    k, cut = got                                   # 相手の列の分け目（列の添字。相手の今の房 q.i より後ろ）
    q = w.pickers[k]
    if w.board is None:                            # cea15 F27: 担当の固定。分け目の手前の畝と、分け目の畝の向き
        way = row_way(q.seq, cut - 1) or w.help_dir.get(k, 1.0)
        w.help_dir[k], w.help_dir[pid] = way, -(row_way(q.seq, cut) or way)
    else:
        run = q.seq[-1].y - q.seq[0].y             # cea15 F22: 分ける前の列の向き
        way = w.help_dir.get(k, 1.0) if abs(run) <= _TOL else math.copysign(1.0, run)   # 同じ y の房だけなら、前に控えた向き
        w.help_dir[k], w.help_dir[pid] = way, -way   # 手伝う人は、末尾から相手の方へ摘む
    mine = tuple(reversed(q.seq[cut:]))            # 末尾から相手の方へ摘む
    q.seq = q.seq[:cut]
    d = geometry.field_distance(h.pos, (mine[0].x, mine[0].y), w.field.H, w.lane_pitch)
    from_owner = all(e.helper != k for e in w.help_log)   # 相手は、自分で取った単位を摘んでいた（手伝った事が無い）
    w.help_log.append(HelpEvent(t_end=w.tick_end, helper=pid, target=k, n=len(mine),
                                kg=sum(b.mass for b in mine), walk_m=d, from_owner=from_owner))
    w.help_partner[pid], w.help_partner[k] = k, pid   # 2 人で 1 つの範囲を、両端から摘む
    h.seq, h.i, h.phase = mine, 0, P.MOVING        # 箱（crate_kg）は持ち越す。次の動作（_move）が歩き出す
    return True
