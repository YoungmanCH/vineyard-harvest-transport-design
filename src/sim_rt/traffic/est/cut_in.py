"""(p5) 人が、乗り物の行く手に入ろうとする時の比べ（cea15-4。手収穫の葡萄畑の、乗り物のすれ違い・混雑）。

要件は 計画書 15-sim-fixes/F9-passing-congestion.md §2.4 の (p5)。純関数だけ（World や候補の状態を受け取らない。値を受けて値を返す）。
長さは m、時間は s、速さは m/s。y は通路に沿った位置。band は横の範囲（全長 ÷ 2 + 0.5。(w5)）。
幅の式は src.domain.vehicle（1e）の passes を使う。書き手 daily-command-list-3c（2026-12-22）。

使う順（人 1 人・乗り物 1 台・人の 1 歩ごと）:
  has_path（見ない乗り物を外す）→ ahead（行く手）→ blocks（歩く前は偽・歩いた先は真 = 新しく通れなくする）→
  行く先で blocks → where_to_compare（比べる場所）→ person_wait_s と、乗り物が失う時間 → cut_in。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from src.domain.vehicle import passes

EPS = 1e-9   # 比べの余裕


class Where(Enum):
    """比べる場所。"""
    DEST = "dest"     # 人の歩いて行く先に、立って摘む人として比べる
    ENTRY = "entry"   # 入る所に立つ人として比べる（歩いて通る間だけ組になる）
    STUCK = "stuck"   # 比べずに待つ（人 1 人の横も通れない機体で、入っても進めない）


class Act(Enum):
    """(p5) の答え。"""
    HOLD = "hold"     # 手前で待つ
    ENTER = "enter"   # 入って摘む（入った後は、乗り物の側が (h5) で決める）


@dataclass(frozen=True)
class Thing:
    """行く手のそばに、もういる人・地面の箱 1 つ。

    y は通路に沿った位置、left は通路の左の側にいるか、edge は外側の端（畝の中心線から。(w3)）。
    人の端は、樹冠に寄った端（0.40。(h4) の「寄っても取れない組」で見るため）。
    渡すのは、その乗り物の (h1) の見ない相手 3 つ（向かう相手で道がその手前か真横で終わる時／回収する箱と
    並ぶ箱／受け渡した相手から離れる向き）を除いた物。除くのは呼ぶ側で、ここの関数の中では除かない。
    """
    y: float
    left: bool
    edge: float


def has_path(toward_me: bool, handling: bool, held_at_entrance: bool,
             asked_at_entrance: bool, waiting_inside: bool = False) -> bool:
    """見ない物: この乗り物の行く手を、この人が見るか（True = 見る）。

    見ない（False）: 自分へ向かう乗り物（toward_me）、止まって用を済ませている乗り物（handling）、
    入口で人・台が離れるのを待っている乗り物（held_at_entrance。走ろうとしていないので、行く手を持たない）。
    入口で道を空けてもらっている乗り物（asked_at_entrance）は、入る通路の、これから通る範囲を行く手に持つ
    （held_at_entrance と両方が真でも、見る）。枕地を走って入口へ向かっている乗り物も、入る通路の、これから
    通る範囲を行く手に持つ（起点の決め 2026-12-22。どの引数も偽で渡す。入口までの秒は person_wait_s の start_s）。
    通路の中で、満杯を待って止まっている乗り物（waiting_inside。(h10)）も、走ろうとしていないので、行く手を
    持たない（起点の決め 2026-12-22。人は (p1) の横の範囲だけを見る）。
    """
    if toward_me or handling or waiting_inside:
        return False
    if asked_at_entrance:
        return True
    return not held_at_entrance


def ahead(y_vehicle: float, y_end: float) -> tuple[float, float]:
    """行く手: 乗り物が、その通路をこれから通る範囲を (小さい方, 大きい方) で返す。

    y_vehicle は乗り物の今の位置（入口で道を空けてもらっている台は、入口の y）。y_end は、その通路での
    道の終わり（行き先へ向かう道なら行き先の止まる所、出口へ向かう道なら出口の枕地）。
    範囲は、機体の中心が通る y である。
    """
    return (min(y_vehicle, y_end), max(y_vehicle, y_end))


def is_solo(width: float, edge: float, pitch: float, side: float, gap: float,
            extra: float = 0.0) -> bool:
    """人 1 人の横も通れない機体か: (edge + gap) + w + extra + side > P（edge は、寄った人の端）。"""
    return not passes(width, edge, None, pitch, side, gap, extra)


def _beside(lo: float, hi: float, span: tuple[float, float], band: float) -> bool:
    """y が lo〜hi の物が、行く手 span のどこかの中心から、同時に band 以内に入るか（(w5)）。

    中心 c が要る範囲は [hi − band, lo + band]。これが span と重なれば、同時に横に入る。
    """
    c_lo, c_hi = max(hi - band, span[0]), min(lo + band, span[1])
    return c_lo <= c_hi + EPS


def blocks(y: float, left: bool, edge: float, others: Sequence[Thing],
           span: tuple[float, float], band: float, width: float, pitch: float, side: float,
           gap: float, extra: float = 0.0) -> bool:
    """y に立つ人（側 left、外側の端 edge）が、行く手 span を、乗り物が通れなくなる形にするか。

    人 1 人の横も通れない機体（is_solo）: 範囲の横に入る時（span のどこかの中心から band 以内）。
    そうでない機体: そこにいる人・箱（others のうち、向かいの側の物）のどれかと、span の中の同じ中心の
    band に同時に入り（(w5)）、「左に要る幅 + w + extra + 右に要る幅 ≤ P」（(w3)(w7)）が成り立たない時。
    others は、その乗り物の (h1) の見ない相手 3 つを、呼ぶ側が除いて渡す（ここでは除かない。渡された物は
    みな組に数える）。span は機体の中心が通る y で、人は、その中心のどれかから band 以内なら「横」である。
    同じ側の物は、組にしない（片側に要る幅は、その側の大きい方の端で決まり、人が加わっても増えるのは
    人の端の分だけ。その分は、向かいの物との組で見る）。
    """
    if is_solo(width, edge, pitch, side, gap, extra):
        return _beside(y, y, span, band)
    for o in others:
        if o.left == left:
            continue
        if not _beside(min(y, o.y), max(y, o.y), span, band):
            continue
        l_edge, r_edge = (edge, o.edge) if left else (o.edge, edge)
        if not passes(width, l_edge, r_edge, pitch, side, gap, extra):
            return True
    return False


def where_to_compare(dest_blocks: bool, solo: bool) -> Where:
    """比べる場所。

    人の歩いて行く先（次の房・戻る元の位置）が、その範囲を通れなくする所にあれば（dest_blocks）、
    そこに立って摘む人として比べる（DEST）。行く先がそうでない時（行く先へは、乗り物の横を通らなければ
    着けない・乗り物がもう行く先を過ぎた）は、人 1 人の横も通れない機体（solo）なら、入っても進めないので
    待つ（STUCK）。そうでない機体なら、歩いて通る間だけ組になるので、入る所に立つ人として比べる（ENTRY）。
    """
    if dest_blocks:
        return Where.DEST
    return Where.STUCK if solo else Where.ENTRY


def person_wait_s(y_vehicle: float, y_spot: float, y_end: float, direction: float, band: float,
                  speed: float, ends_inside: bool, task_s: float, start_s: float = 0.0,
                  y_person: float | None = None, y_goal: float | None = None) -> float:
    """人が待つ時間 [s] = その人が、行く先へ歩いて着けるようになるまで（起点の決め 2026-12-22）。

    乗り物が、その人の入る所 y_spot を通り過ぎ（機体の中心が、横の範囲だけ先へ出る）、かつ、人の今の位置
    y_person と行く先 y_goal の間（± 横の範囲）からいなくなる時。つまり、機体の中心が、y_spot・y_person・
    y_goal のうち、進む向きでいちばん先の点より、横の範囲だけ先へ出るまで。
    y_spot は人の入る所（where_to_compare が DEST なら行く先、ENTRY なら入る所）。y_person は人の今の位置、
    y_goal は歩いて行く先（ほかの通路・枕地なら、歩いて出る端の y）。渡さない点（None）は、見ない。
    direction は乗り物の進む向き（+1・−1）。y_end は、その通路での道の終わり。
    ・道の途中で、そこまで出る: (いちばん先の点までの長さ + band) ÷ speed。
    ・その前に枕地へ出る（ends_inside が偽）: 道の残り ÷ speed。
    ・その前に通路の中で終わる（ends_inside が真。そこで用を済ませる）: 道の残り ÷ speed + task_s
      （task_s は用の時間。交換の時間。箱を積みに行く台は、1 箱積む時間）。
    start_s は、乗り物が、その通路を走り始めるまでの秒（入口で道を空けてもらっている台が、頼んだ人が出るのを
    待つ秒。枕地を走って入口へ向かっている台は、入口までの道のり ÷ 速さ。通路の中を走っている台は 0）。
    上の 3 つのどれにも足す（起点の決め 2026-12-22:「通り過ぎるまで」に含まれる）。
    """
    points = [y for y in (y_spot, y_person, y_goal) if y is not None]
    past = max(direction * (y - y_vehicle) for y in points) + band
    run = max(direction * (y_end - y_vehicle), 0.0)
    if run + EPS >= past:
        return start_s + past / speed
    if ends_inside:
        return start_s + run / speed + task_s
    return start_s + run / speed


def waits(person_wait: float, weight: float, vehicle_loss: float) -> bool:
    """人が待つ時間 × 重み ≤ 乗り物が失う時間 なら、手前で待つ（True）。長ければ、入って摘む。

    同じ値は待つ（待つ 0・失う 0 なら 0 ≤ 0 で待つ。待つ時間が 0 より大きく、失う時間が 0 なら、入る）。
    vehicle_loss が −∞（人が入る前から、乗り物の見込みが ∞ の時に、呼ぶ側が渡す印）の時は、いつも入って摘む（False）。
    """
    return person_wait * weight <= vehicle_loss + EPS


def cut_in(where: Where, person_wait: float, weight: float, vehicle_loss: float) -> Act:
    """(p5) の答え。人が、見る乗り物（has_path）の行く手に、新しく通れなくする形で入る時にだけ呼ぶ
    （当たらない歩きは、呼ぶ側が比べずに歩かせる）。where は where_to_compare の値。

    STUCK は比べずに HOLD。ほかは waits で決める。
    """
    if where is Where.STUCK:
        return Act.HOLD
    return Act.HOLD if waits(person_wait, weight, vehicle_loss) else Act.ENTER
