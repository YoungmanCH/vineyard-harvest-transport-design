"""作業範囲の共有部品（layout）: 経路の走査と収量付与（仕立て非依存）。

値オブジェクト（RowSeg / HarvestPlot）は models 層、距離・株数の純関数は geometry 層。作業者→畝の
**割り当て（分割）は仕立てごと**で domain/training/ が担う。当モジュールはそれらが共有する2部品:
- make_plot            … セグメント列に収量を付けて HarvestPlot を作る（面分配は呼ぶ側が yield_per_vine に織り込む）。
- position / progress  … route を蛇行で歩いた実位置 ↔ 進捗（互いに逆関数）。全 topology 共有。
- subpath              … 進捗 [f0,f1] のポリライン（viz の収穫区間の動き）。
config 非依存に保つため、畝間/株間/1株収量は呼び出し側（training）から注入する。設計: proposals_v1/09。
"""
from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from math import ceil, exp, floor

from . import geometry
from .condition import Condition, CropSpec
from .models.bunch import Bunch
from .models.canopy import Canopy
from .models.field import Coordinate, Field
from .models.harvest_plot import HarvestPlot, RowSeg
from .models.planting import Planting
from .models.training_spec import TrainingSpec
from .models.vine import Vine
from .models.vine_line import VineLine


def make_plot(
    segs: Iterable[RowSeg],
    vine_spacing: float,
    yield_per_vine: float,
) -> HarvestPlot:
    """畝セグメント列に収量を付けて HarvestPlot を作る（総収量 = 全区間の株数 × 1株収量）。

    収量の分配（VSP の両面＝1面あたり1/2 等）は**呼ぶ側（仕立て）が `yield_per_vine` に織り込む**。
    共有ヘルパは分配を知らない（topology 非依存）。範囲変更は新 segs で呼び直すだけ（HarvestPlot は frozen）。
    """
    segs = tuple(segs)
    yield_kg = sum(
        geometry.vines_per_row(s.length, vine_spacing)
        for s in segs
    ) * yield_per_vine
    return HarvestPlot(segs=segs, yield_kg=yield_kg)


def position(segs: tuple[RowSeg, ...], fraction: float) -> Coordinate:
    """route(順序付き segs) を蛇行で歩いた進捗 fraction ∈ [0, 1] の実位置 (x, y) [m]。

    偶数番=下→上、奇数番=上→下（boustrophedon）。位置は「歩いた長さの割合」で決まる。
    """
    if not segs:                              # 担当 seg ゼロ（degenerate な割当・空 yaml 区間等）＝fail-fast
        raise ValueError("position: empty segs（担当範囲が空の作業者。割当を確認）")
    f = min(max(fraction, 0.0), 1.0)
    total = sum(s.length for s in segs)
    if total <= 0:                            # 全長0（ゼロ長 seg のみ）＝先頭の起点に張り付き
        s = segs[0]
        return (s.x, s.y0)

    target = f * total                       # 先頭から歩いた距離
    acc = 0.0
    for i, s in enumerate(segs):
        if target < acc + s.length:          # この畝の途中にいる
            within = target - acc
            y = s.y0 + within if i % 2 == 0 else s.y1 - within
            return (s.x, y)
        acc += s.length

    last = len(segs) - 1                      # f=1.0: 最終畝の終端
    s = segs[last]
    return (s.x, s.y1 if last % 2 == 0 else s.y0)


def subpath(segs: tuple[RowSeg, ...], f0: float, f1: float) -> tuple[Coordinate, ...]:
    """蛇行経路を進捗 [f0, f1] に限定したポリライン（picker の収穫区間の動き＝viz 再生用）。

    同一畝内（境界をまたがない）なら [position(f0), position(f1)] の直線。畝境界をまたぐと、その畝の
    出口頂点と次の畝の入口頂点（圃場端の横断＝進捗0の連結）を挟む。position と同じ蛇行定義に従う。
    """
    f0, f1 = min(max(f0, 0.0), 1.0), min(max(f1, 0.0), 1.0)
    if f1 < f0:
        f0, f1 = f1, f0
    pts: list[Coordinate] = [position(segs, f0)]
    total = sum(s.length for s in segs)
    if total > 0:
        acc = 0.0
        for i, s in enumerate(segs[:-1]):
            acc += s.length
            fb = acc / total                       # 畝 i の出口の進捗
            if f0 < fb < f1:                        # この境界を区間内でまたぐ
                # 畝 i の出口
                pts.append((s.x, s.y1 if i % 2 == 0 else s.y0))
                nxt = segs[i + 1]

                # 畝 i+1 の入口
                pts.append((nxt.x, nxt.y0 if (i + 1) % 2 == 0 else nxt.y1))

    pts.append(position(segs, f1))
    return tuple(pts)


def progress(segs: tuple[RowSeg, ...], x: float, y: float) -> float:
    """position の逆: 実位置 (x, y) に対応する進捗 f∈[0,1]（収穫済み判定＝viz の苗木消滅に使う）。

    x が最も近い畝(seg)を現在地とみなし、そこまでの累積長＋畝内で歩いた距離を総長で割る。
    **前提**: VSP の両面は畝中心 ±δ（δ=face_offset）で x により区別する。面と隣畝を取り違えないため
    `δ < rw/2`（畝幅の半分）が必要で、これは VSP.build_plots が fail-fast 検証する。
    """
    total = sum(s.length for s in segs)
    if total <= 0:
        return 0.0
    i = min(range(len(segs)), key=lambda j: abs(segs[j].x - x))
    prior = sum(segs[j].length for j in range(i))
    s = segs[i]
    within = (y - s.y0) if i % 2 == 0 else (s.y1 - y)       # 畝内で歩いた距離（向き考慮）
    return (prior + min(max(within, 0.0), s.length)) / total


Interval = tuple[float, float]   # (lo, hi): 果房を実らせない y の開区間（横断用の通路の帯・cea03b）


def aisle_bands(aisles: tuple[float, ...], width: float) -> tuple[Interval, ...]:
    """横断用の通路の帯（開区間 (c − w/2, c + w/2)）。通路が無いか幅 0 なら空＝果房は減らない（従来・cea03b）。"""
    if not aisles or width <= 0.0:
        return ()
    return tuple((c - width / 2.0, c + width / 2.0) for c in aisles)


def _reverse_bunches(v: Vine) -> Vine:
    """下降列の樹：果房も逆順にして「樹内の収穫向き」を「畝の進行向き」に一致させる。

    grow_bunches は果房を常に下→上で実らせるため、上→下に進む列ではそのままだと樹ごとに
    下→上に戻る鋸歯状になる。果房を逆順（上→下）にすれば畝を一方向に滑らかに掃く。
    """
    return Vine(v.x, v.y, tuple(reversed(v.bunches)))


def harvest_order(vines: tuple[Vine, ...]) -> tuple[Vine, ...]:
    """収穫順：畝の列(同一 x)ごとに束ね、x 昇順・列内 y 昇順・隣の列は y 反転（serpentine）。

    棚は 1 畝=1 列、VSP は 1 畝=2 列（両面 x=中心±δ）。偶数列=下→上 / 奇数列=上→下 の蛇行
    （position の boustrophedon と同じ考え方だが、反転の基準は seg 順でなく**列インデックス i（x 昇順の通し番号）**。
    こちらは vine 列（sim_rt の seq）系統、position は segs 系統で別データを流れる）。奇数列は樹順だけでなく
    **各樹の果房も逆順**にして畝を一方向に滑らかに掃く（下降列の樹間で下→上に戻る鋸歯を消す）。同一列の樹は
    build_planting が同一 x で生成するため x 完全一致で列にまとめられる（量子化・丸め不要＝堅牢）。
    """
    by_x: dict[float, list[Vine]] = defaultdict(list)
    for v in vines:
        by_x[v.x].append(v)
    out: list[Vine] = []
    for i, x in enumerate(sorted(by_x)):
        col: list[Vine] = sorted(by_x[x], key=lambda v: v.y)
        if i % 2 == 0:
            out += col                                          # 偶数列=下→上（果房も下→上のまま）
        else:
            # 奇数列=上→下（樹も果房も逆順＝滑らかな下降）
            out += [_reverse_bunches(v) for v in reversed(col)]
    return tuple(out)


def grow_bunches(
    cx: float,
    cy: float,
    canopy: Canopy,
    total_kg: float,
    bunch_mass: float,
    *,
    exclude: tuple[Interval, ...] = (),   # cea03b: この y の区間（開区間）には果房を実らせない
) -> tuple[Bunch, ...]:
    """樹（中心 (cx, cy)）が樹冠 canopy に総収量 total_kg を実らせた果房列を返す。

    果房は bunch_mass 刻みで均等（Σmass = total_kg）。収穫順＝列(x)を外側に、各列で y を掃く蛇行
    （垣根と同じ収穫動作）。`cols = floor(√(n·width/length))` で、width が小さいほど1列（畝線上＝線）、
    大きいほど多列（面）になる。F12: 幅が canopy.one_pass_width 以下の樹冠（1 回の通過で両側に手が届く線）は、
    房の数に依らず 1 列にする（反収で房が増えても、株の中を上って下らない）。

    仕立て差に専用コードは無く、ここへ渡る canopy/crop_yield（config）だけで出し分く（一文字=細い線
    width≈0.3 等）。これは静的な果房配置の差。収穫の「動き」（移動・待ち）の差は実行時エンジン（sim_rt）で初めて出る。

    cea03b: exclude（横断用の通路の帯）に入る果房は作らない。1 個の質量は変えないので、作らなかった分だけ
    その株の収量が減る。exclude が空なら、従来と同じ果房を同じ順で返す。
    """
    n: int = max(1, round(total_kg / bunch_mass))
    m: float = total_kg / n
    # 列の数。1 回で届く幅（one_pass_width）以下の樹冠は、房の数に依らず 1 列（F12）。
    # それより広い樹冠は、幅に完全に収まる列の数（floor）。
    cols: int = max(
        1,
        floor((n * canopy.width / canopy.length) ** 0.5)
    ) if canopy.width > canopy.one_pass_width else 1     # F12: 細い樹冠は 1 列（元は width > 0）
    per: int = ceil(n / cols)
    out: list[Bunch] = []
    for i in range(n):
        c, j = divmod(i, per)
        fy: float = (j + 0.5) / per
        x: float = cx + ((c + 0.5) / cols - 0.5) * canopy.width
        # 列ごと蛇行
        y: float = cy + ((1.0 - fy if c % 2 else fy) - 0.5) * canopy.length
        if exclude and any(lo < y < hi for lo, hi in exclude):   # cea03b: 横断用の通路の帯の果房は実らせない
            continue
        out.append(Bunch(x, y, m))
    return tuple(out)


def crate_closings(seq: tuple[Bunch, ...], box_kg: float) -> list[tuple[int, Bunch]]:
    """収穫順 seq を摘むとき、各箱 k が満杯になる果房 (k, 締めた果房) の列。

    集荷点＝その果房の位置。総量が箱容量の倍数でない場合、最終果房が部分箱（最後の k）を締める。
    """
    out: list[tuple[int, Bunch]] = []
    acc: float = 0.0
    k: int = 0
    for b in seq:
        acc += b.mass
        while acc >= (k + 1) * box_kg - 1e-9:
            out.append((k, b))
            k += 1
    if seq and (not out or out[-1][1] is not seq[-1]):
        # 端数＝部分箱
        out.append((k, seq[-1]))
    return out


def vines_on_line(cx: float, h: float, spec: TrainingSpec, yield_factor: float, *,
                  bands: tuple[Interval, ...] = ()) -> tuple[Vine, ...]:
    """畝内の x=cx の線に株間刻みで樹を植え、各樹に果房を実らせる（収量は yield_factor 倍）。

    cea03b: bands（横断用の通路の帯）に入る果房は実らせない。果房が 1 つも残らない株は植えない。
    bands が空なら従来と同じ。
    """
    if spec.canopy is None or spec.bunch_mass is None:
        raise ValueError(
            "build_planting には canopy と bunch_mass が必要（training yaml に未設定）"
        )
    k: int = max(1, geometry.vines_per_row(h, spec.vine_spacing))
    out: list[Vine] = []
    for i in range(k):
        cy: float = (i + 0.5) * h / k
        bunches = grow_bunches(
            cx,
            cy,
            spec.canopy,
            spec.yield_per_vine * yield_factor,
            spec.bunch_mass,
            exclude=bands,
        )
        if bands and not bunches:                 # cea03b: 帯に丸ごと入った株は植えない
            continue
        out.append(Vine(cx, cy, bunches))
    return tuple(out)


def build_planting(cond: Condition, lines: tuple[VineLine, ...]) -> Planting:
    """仕立ての vine_lines から物理世界（樹・果房・支柱・通路）を組む。N・割当に依存しない。"""
    spec: TrainingSpec = cond.training
    field: Field = cond.field
    m_rows, rw = geometry.row_grid(field.W, spec.row_spacing)
    # 通路＝畝中心（歩く線）
    centers: list[float] = [(r + 0.5) * rw for r in range(m_rows)]
    bands = aisle_bands(field.aisles, field.aisle_width)   # cea03b: 横断用の通路の帯（無ければ空）
    vines: tuple[Vine, ...] = tuple(
        v for xc in centers for ln in lines
        for v in vines_on_line(xc + ln.dx, field.H, spec, ln.yield_factor, bands=bands)
    )
    return Planting(vines, tuple(centers))


CROP_SEED_STEP = 1_000_003   # cea19: 実の付き方の乱数の種 = この値 × (反復の種 + 1)。作業者の速さの乱数（種 = 反復の種）と分ける


def _loss_weights(planting: Planting, crop: CropSpec, rng: random.Random) -> list[float]:
    """樹（planting.vines の順）ごとの、房の失いやすさ = 畝の倍率 × 株の倍率（cea19）。

    倍率は exp(ばらつき × 正規乱数) で、ばらつきが 0 なら 1。株は、同じ畝の、同じ y の樹の集まり（棚は樹 1 つ。
    垣根は左右の面の樹 2 つで、1 株の実を半分ずつ持つ）。同じ株の樹は、同じ株の倍率を使う。
    乱数を引く順は、畝の倍率（x の小さい畝から）→ 樹ごとに 1 つ（planting.vines の順）。株の倍率は、その株で
    先に並ぶ樹の分で、後に並ぶ樹の分は使わない（引く数を樹の数にしておくと、この後に引く房ごとの乱数が、
    株の組み方に依らない）。
    """
    lanes: list[float] = sorted(planting.lane_xs)
    row_w: list[float] = [exp(crop.row_spread * rng.gauss(0.0, 1.0)) for _ in lanes]
    stock_w: dict[tuple[int, float], float] = {}
    out: list[float] = []
    for v in planting.vines:
        r: int = min(range(len(lanes)), key=lambda k: abs(lanes[k] - v.x))
        w: float = exp(crop.vine_spread * rng.gauss(0.0, 1.0))
        out.append(row_w[r] * stock_w.setdefault((r, v.y), w))
    return out


def thin_planting(planting: Planting, crop: CropSpec, seed: int) -> Planting:
    """組んだ圃場から、その年の実の付き方（crop）のとおりに房を除いた圃場を返す（cea19）。

    残る房の位置・質量・順は、元のまま。房が 1 つも残らない樹は外す（cea03b の通路の帯と同じ扱い）。
    乱数は seed（反復の種）だけで決まる。同じ圃場・同じ crop・同じ seed なら、運び方・台数・積載に依らず同じ房が残る。
    回分け: 全部の房を乱数で並べ替え、並びの番号を回数で割った余りが同じ房を 1 つの回にする。並べ替えは房の数と
    seed で決まる（回数に依らない）ので、同じ回数の各回は、互いに重ならず、合わせると元の圃場になる。
    回ごとの房の数の差は 1 以内。
    被害: 失う房の数は round(loss × 房の数)。房ごとに「指数乱数 ÷ 失いやすさ」を引き、小さい順に失う
    （失いやすさに比例した確率で、重ならないように選ぶ決まった方法）。失いやすさ = 畝の倍率 × 株の倍率
    （_loss_weights。ばらつきが 0 なら 1 で、どの房も同じ確率）。乱数を引く順は、畝の倍率（x の小さい畝から）
    → 樹ごとに 1 つ（planting.vines の順）→ 房（樹の順・樹の中の房の順）。
    樹の列（同じ x の樹。棚は畝、垣根は面）のどれかが空になる時は止める（収穫の単位の数が変わるため）。
    """
    rng = random.Random(CROP_SEED_STEP * (seed + 1))
    vines = planting.vines
    slots: list[tuple[int, int]] = [(vi, bi) for vi, v in enumerate(vines) for bi in range(len(v.bunches))]
    n: int = len(slots)
    if crop.passes > 1:
        order: list[int] = list(range(n))
        rng.shuffle(order)
        gone = {slots[i] for pos, i in enumerate(order) if pos % crop.passes != crop.pass_no - 1}
    else:
        vine_w: list[float] = _loss_weights(planting, crop, rng)
        keys: list[float] = [rng.expovariate(1.0) / vine_w[vi] for vi, _ in slots]
        lost: int = round(crop.loss * n)
        gone = {slots[i] for i in sorted(range(n), key=lambda i: (keys[i], i))[:lost]}
    out: list[Vine] = []
    for vi, v in enumerate(vines):
        kept: tuple[Bunch, ...] = tuple(b for bi, b in enumerate(v.bunches) if (vi, bi) not in gone)
        if kept:
            out.append(Vine(v.x, v.y, kept))
    if {v.x for v in out} != {v.x for v in vines}:
        raise ValueError("実の付き方: 房が 1 つも残らない樹の列がある（収穫の単位の数が変わる）")
    return Planting(tuple(out), planting.lane_xs)
