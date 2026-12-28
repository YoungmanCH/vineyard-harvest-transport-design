"""毎 tick の見張り（15-4 の作り直し）。いつでも成り立つ決まりを、World と寸法だけから数える。

読むもの: 人（pos・phase・seq・i・pick_left・crate_kg・phase_s・credit_s）、台（pos・phase・serving・goal・target・
bin_count・busy_s）、地面の箱（w.ground）、w.lane_pitch・w.field・w.delivered_kg、寸法（Rules）。
混雑の状態（w.traffic）は読まない。幅の式は、要件 (w3)(w5)(w7) から、ここに書いた（sim の関数を呼ばない）。
呼び方: 毎 tick、台を動かした後に `monitor(w, t)`（t は、その tick の終わりの時刻）。
破れは `viol` に (種類, 時刻, 台, 人) で控える（箱は "c番号"、台どうしは相手の台の番号、無ければ None）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.sim_rt.state import P, R

if TYPE_CHECKING:
    from src.domain.ports import PhysicsParams
    from src.sim_rt.state import World

EPS = 1e-9
Who = int | str | None
Viol = tuple[str, float, int | None, Who]
Shut = list[tuple[str, float]]                   # (物, y)。人は "p番号"、箱は "c番号"、台は "r番号"


@dataclass(frozen=True)
class Rules:
    """設定の寸法 [m]。sizes は台ごとの（全幅 w, 全長 L）。端は、畝の中心線からの外側の端。"""
    pitch: float                                # 畝間 P
    height: float                               # 畝の長さ H（枕地は y ≤ 0 と y ≥ H）
    sizes: tuple[tuple[float, float], ...]
    e_crate: float                              # 地面の箱の端（箱の短い辺）
    side: float = 0.3                           # 畝の中心線から機体まで
    gap: float = 0.5                            # 人・箱から機体まで
    pass_gap: float = 0.5                       # 台どうしの間
    e_work: float = 0.75                        # 摘む人の端
    e_yield: float = 0.40                       # 寄った人の端
    stop: float = 2.0                           # 受け渡しの距離
    depot: tuple[float, float] = (0.0, 0.0)
    depot_spots: int = 1
    aisle: bool = True                          # 垣根（通路を数える）。棚は False（V6〜V8 だけ）
    speed: float = 0.5                          # 台の走る速さ [m/s]（V5 の、出て戻る見込み）
    stall_s: float = 7200.0                     # V6
    hold_s: float = 20.0                        # V5
    headland: float = 4.0                       # 枕地の幅（V10）
    body: float = 0.6                           # 人の幅（V10。1 台の試行で、箱の横を台とすれ違う人）

    def band(self, rid: int) -> float:
        """(w5) 横の範囲: 全長 ÷ 2 + 人・箱から空ける幅。"""
        return self.sizes[rid][1] / 2 + self.gap

    @property
    def crate_on_headland(self) -> bool:
        """(p3) 枕地（畝の端）に箱を置けるか。枕地の幅: 箱の短い辺 + 0.5 + 台 +（2 台以上: 0.5 + 台 + 0.3／1 台: 0.5 + 人）
        ≤ 枕地の幅。となりの通路の入口の幅: 短い辺の半分 + 0.5 + いちばん広い台 + 0.90（向かいに寄った人）≤ 畝間。"""
        ws = sorted((s[0] for s in self.sizes), reverse=True)
        rest = self.pass_gap + ws[1] + self.side if len(ws) >= 2 else self.gap + self.body
        return (self.e_crate + self.gap + ws[0] + rest <= self.headland + EPS
                and self.e_crate / 2 + self.gap + ws[0] + self.e_yield + self.gap <= self.pitch + EPS)

    def wait_anywhere(self, rid: int) -> bool:
        """(h10) いつでも入って待つ機体か: 止まった機体の横を、寄った人が、反対側に寄った人か箱がいても通れる。
        すれ違える世界で 2 台以上の時は、横に並びうる 1 台の分（全幅 + 0.5）を足して見る。この機体には、
        満杯を待つ場所の決まり（V4・V5）を当てない。"""
        w = self.sizes[rid][0]
        other = max(self.e_yield, self.e_crate) + self.gap
        extra = w + self.pass_gap if len(self.sizes) >= 2 and not self.one_lane else 0.0
        return self.e_yield + self.gap + w + extra + other <= self.pitch + EPS

    @property
    def one_lane(self) -> bool:
        """(w2) すれ違えない組が 1 つでもある世界か。"""
        n = len(self.sizes)
        ws = [s[0] for s in self.sizes]
        return any(ws[i] + ws[j] + 2 * self.side + self.pass_gap > self.pitch + EPS
                   for i in range(n) for j in range(i + 1, n))


def rules_from(w: "World", phys: "PhysicsParams", canopy_half: float = 0.15) -> Rules:
    """世界と設定（phys.traffic）から寸法を読む。canopy_half は樹冠の半幅（仕立ての canopy.width ÷ 2。
    World は持たないので、呼ぶ側が渡す。面の位置 face_offset = w.lane_pitch.wall とは別の値）。"""
    tp = phys.traffic                                              # type: ignore[attr-defined]
    lp = w.lane_pitch
    wall = canopy_half
    aisle = getattr(lp, "kind", "row") == "aisle"
    size = (float(tp.vehicle.width), float(tp.vehicle.length))
    return Rules(pitch=float(lp), height=w.field.H, sizes=tuple(size for _ in w.robots),
                 e_crate=float(tp.crate.width), side=tp.side_margin, gap=tp.person_gap,
                 pass_gap=tp.pass_gap, e_work=wall + tp.person.work_width,
                 e_yield=wall + tp.person.yield_width, stop=w.pickup_radius,
                 depot=w.field.depot, depot_spots=tp.depot_spots, aisle=aisle,
                 speed=float(phys.robot.speed), headland=float(tp.headland_width))


def need(edge: float | None, side: float, gap: float) -> float:
    """(w3) 片側に要る幅。"""
    return side if edge is None else max(side, edge + gap)


def fits(ru: Rules, width: float, left: float | None, right: float | None,
         extra: float = 0.0) -> bool:
    """(w3)(w7) 左に要る幅 + w + Σ(並ぶ台の全幅 + 0.5) + 右に要る幅 ≤ P。"""
    total = need(left, ru.side, ru.gap) + width + extra + need(right, ru.side, ru.gap)
    return total <= ru.pitch + EPS


@dataclass
class _Run:
    """続いている出来事（始まりの時刻・tick 数）。"""
    t0: float
    n: int = 0
    fill_s: float = 0.0                          # V5: 止め始めた時の、相手が満杯になるまでの見込み
    back_s: float = 0.0                          # V5: 止め始めた時の、近い枕地へ出て戻る見込み
    shut: Shut = field(default_factory=list)     # V4w: 始まりの tick に、道をふさいでいた物


@dataclass
class Monitor:
    rules: Rules
    viol: list[Viol] = field(default_factory=list)
    count: dict[str, int] = field(default_factory=dict)
    info: dict[str, int] = field(default_factory=dict)       # 破れでない数（見張りが働いた事の確かめ用）
    v4_ticks: int = 0
    v4_longest_s: float = 0.0
    v4_eps: list[tuple[float, float, int, int]] = field(default_factory=list)   # 秒・始まり・台・相手
    v4w_ticks: int = 0                          # V4 の所だが、待つ所への道に、今 通れない組・台が在る tick（破れでない）
    v4w_longest_s: float = 0.0
    v4w_eps: list[tuple[float, float, int, int, Shut]] = field(default_factory=list)  # 秒・始まり・台・相手・ふさいだ物
    v5_n: int = 0
    v5_longest_s: float = 0.0
    v5_eps: list[tuple[float, float, int, int, float, float]] = field(default_factory=list)
    # ↑ 秒・始まり・台・人・止め始めた時の「相手が満杯になるまでの見込み」・「近い枕地へ出て戻る見込み」
    v9_max: int = 0
    v9_over: list[tuple[int, str, int, int]] = field(default_factory=list)   # 台・用事・通路・回数（3 超）
    stalled: bool = False
    dt: float = 0.5
    visits: bool = False                        # cea15 F29: 巡回型（満杯でない人も訪ねて、受け取らずに次の人へ離れる配車）
    keep: int = 2000                            # viol に控える上限（数は count に全部入る）

    def __post_init__(self) -> None:
        self._rpos: list[tuple[float, float]] | None = None
        self._rtarget: list[int | None] = []
        self._ppos: list[tuple[float, float]] = []
        self._pst: list[tuple[float, float, float, float]] = []
        self._pphase: list[P] = []
        self._last: dict[int, dict[tuple[str, int], float]] = {}   # 台 → {(p|c, 番号): y}。受け渡した・積んだ所
        self._handed: dict[int, set[int]] = {}
        self._rbusy: list[float] = []
        self._rbusy2: list[float] = []            # 2 tick 前の busy_s
        self._pyield: list[float] = []            # 人ごとの、前の tick までの YIELD の秒
        self._rserv: list[int | None] = []
        self._v2: set[tuple[int, ...]] = set()
        self._v4: dict[int, _Run] = {}
        self._v4pid: dict[int, int] = {}
        self._v4w: dict[int, _Run] = {}
        self._v4wpid: dict[int, int] = {}
        self._v5: dict[tuple[int, int], _Run] = {}
        self._prog: tuple[float, float] | None = None
        self._t_prog = 0.0
        self._job: dict[int, tuple[tuple[str, int | None, int | None], dict[int, int]]] = {}
        self._rkey: list[int | None] = []

    # ---- 部品 ----
    def _key(self, pos: tuple[float, float]) -> int | None:
        """pos のいる通路の番号（枕地・棚は None）。通路 k の中心は x = k·P。"""
        ru = self.rules
        if not ru.aisle or pos[1] <= EPS or pos[1] >= ru.height - EPS:
            return None
        return round(pos[0] / ru.pitch)

    def _note(self, kind: str, t: float, rid: int | None, who: Who) -> None:
        self.count[kind] = self.count.get(kind, 0) + 1
        if len(self.viol) < self.keep:
            self.viol.append((kind, t, rid, who))

    def _edges(self, w: "World", k: int, y: float, band: float, skip: set[Who]
               ) -> tuple[float | None, float | None, list[Who], list[float]]:
        """通路 k の、y ± band に同時にいる人（寄った端）・箱の、左右の外側の端と、その相手・y。"""
        ru = self.rules
        cx = k * ru.pitch
        left: float | None = None
        right: float | None = None
        who: list[Who] = []
        ys: list[float] = []
        items: list[tuple[Who, tuple[float, float], float]] = []
        for pid, p in enumerate(w.pickers):
            if p.phase is not P.DONE:
                items.append((pid, p.pos, ru.e_yield))
        for g in w.ground:
            items.append((f"c{g.cid}", g.pos, ru.e_crate))
        for name, pos, e in items:
            if name in skip or self._key(pos) != k or abs(pos[1] - y) > band - EPS:
                continue
            if pos[0] < cx:
                left = e if left is None else max(left, e)
            else:
                right = e if right is None else max(right, e)
            who.append(name)
            ys.append(pos[1])
        return left, right, who, ys

    def _extra(self, w: "World", rid: int, k: int, ys: list[float],
               at: list[tuple[float, float]]) -> tuple[float, list[int]]:
        """(h11) 同じ通路で、ys のどれかを自分の横の範囲に入れている、ほかの台の Σ(全幅 + 0.5)。"""
        ru = self.rules
        cars = [q for q in range(len(w.robots)) if q != rid and self._key(at[q]) == k
                and any(abs(y - at[q][1]) <= ru.band(q) - EPS for y in ys)]
        return sum(ru.sizes[q][0] + ru.pass_gap for q in cars), cars

    def _exempt(self, w: "World", rid: int, k: int, y0: float, y1: float) -> set[Who]:
        """(h1) 見ない相手: ①向かう相手（通り越さない時）②回収する箱と並ぶ箱 ③受け渡した・積んだ所から離れる向き。"""
        ru = self.rules
        r = w.robots[rid]
        band = ru.band(rid)
        out: set[Who] = set()

        def crossed(y: float) -> bool:
            return (y0 - y) * (y1 - y) < -EPS

        def away(y: float) -> bool:
            return abs(y1 - y) >= abs(y0 - y) - EPS and not crossed(y)

        if r.phase is R.TO_PICKUP and r.serving is not None:
            py = w.pickers[r.serving].pos[1]
            passes = crossed(py)
            d = r.goal[1] - y0 if r.goal is not None else 0.0
            # 見込んだ場所へ向かう向きに動いた時だけ、道の先を見る（枕地へ出る分は、出る分だけで見る。(h1)①）
            if r.goal is not None and self._key(r.goal) == k and (y1 - y0) * d > EPS:
                end = y0 if abs(d) <= ru.stop else r.goal[1] - (ru.stop if d > 0 else -ru.stop)
                passes = passes or min(y0, end) + EPS < py < max(y0, end) - EPS
            if not passes:
                out.add(r.serving)
        if r.target is not None and self._key(r.target.pos) == k:
            ty = r.target.pos[1]
            out |= {f"c{g.cid}" for g in w.ground
                    if self._key(g.pos) == k and abs(g.pos[1] - ty) <= band + EPS}
        for pid in self._handed.get(rid, ()):    # ①: 向かう相手へ寄って、この tick に受け渡しを始めた
            if not crossed(w.pickers[pid].pos[1]):
                out.add(pid)
        for (kind, num), ly in self._last.get(rid, {}).items():
            if kind == "p":
                if away(w.pickers[num].pos[1]):
                    out.add(num)
            else:
                out |= {f"c{g.cid}" for g in w.ground if self._key(g.pos) == k
                        and abs(g.pos[1] - ly) <= band + EPS and away(g.pos[1])}
        return out

    # ---- 毎 tick ----
    def __call__(self, w: "World", t: float) -> None:
        ru = self.rules
        now = [r.pos for r in w.robots]
        pnow = [p.pos for p in w.pickers]
        if self._rpos is None:
            self._rpos, self._ppos = list(now), list(pnow)
            self._pphase = [p.phase for p in w.pickers]
            self._pst = [(p.pos[0], p.pos[1], p.pick_left, p.crate_kg) for p in w.pickers]
            self._rtarget = [None for _ in w.robots]
            self._rkey = [None for _ in w.robots]
            self._rbusy = [r.busy_s for r in w.robots]
            self._rbusy2 = list(self._rbusy)
            self._pyield = [p.phase_s.get(P.YIELD, 0.0) for p in w.pickers]
            self._rserv = [r.serving for r in w.robots]
            self._rphase = [r.phase for r in w.robots]   # 前の tick の終わり（= この tick の初め）の台の相（V3）
            self._crates = {g.cid for g in w.ground}     # もう見た箱（V10）
            self._rmoved = [False for _ in w.robots]     # 前の tick に、台の位置が変わったか
            self._beside: dict[int, set[Who]] = {}       # 台 → 動き出した時に、もう横にいて、離れ続けている人・箱
            self._passes: dict[int, dict[Who, bool]] = {}    # 台 → 今の 1 回で数えた人 → V1b だけか
            self._unload: dict[int, float] = {}          # 拠点で降ろしている台 → 前の tick の荷役の残り
            self._pgave = [p.handed_kg for p in w.pickers]    # cea15 F22: 人ごとの、荷台に載せた箱の重さ
        old = self._rpos
        self._handed: dict[int, set[int]] = {}   # この tick に受け渡しを始めた（台 → 相手）
        moved = [abs(a[0] - b[0]) + abs(a[1] - b[1]) > EPS for a, b in zip(now, old)]
        keys = [self._key(q) for q in now]

        # 受け渡し・積み込みを覚える（(h1)③）
        for pid, p in enumerate(w.pickers):
            if self._pphase[pid] is not P.EXCHANGING and p.phase is P.EXCHANGING:
                pk = self._key(p.pos)               # 同じ通路の台だけ（隣の通路の台と取り違えない）
                near = [(0 if pid in (r.serving, self._rserv[q]) else 1, abs(now[q][1] - p.pos[1]), q)
                        for q, r in enumerate(w.robots)
                        if (keys[q] == pk if pk is not None and keys[q] is not None
                            else abs(now[q][0] - p.pos[0]) <= ru.pitch / 2 + EPS) and
                        abs(now[q][1] - p.pos[1]) <= ru.stop + ru.band(q)]
                if near:
                    self._last.setdefault(min(near)[2], {})[("p", pid)] = p.pos[1]
                    self._handed.setdefault(min(near)[2], set()).add(pid)
        for rid, r in enumerate(w.robots):                   # cea15 F22: 追従は 0 秒で載せる（交換の相が無い）
            if r.mate is not None and w.pickers[r.mate].handed_kg > self._pgave[r.mate] + EPS:
                self._last.setdefault(rid, {})[("p", r.mate)] = w.pickers[r.mate].pos[1]
                self._handed.setdefault(rid, set()).add(r.mate)
        self._pgave = [p.handed_kg for p in w.pickers]
        for rid, r in enumerate(w.robots if self.visits else ()):   # cea15 F29: 巡回型。訪ねた（受け渡しの距離まで着いた）相手から、受け取らずに次の人へ
            was = self._rserv[rid]
            if (was is not None and r.serving not in (None, was) and self._rphase[rid] is R.TO_PICKUP
                    and ((old[rid][0] - w.pickers[was].pos[0]) ** 2 + (old[rid][1] - w.pickers[was].pos[1]) ** 2) ** 0.5
                    <= ru.stop + EPS):
                self._last.setdefault(rid, {})[("p", was)] = w.pickers[was].pos[1]
        for rid, r in enumerate(w.robots):
            cid = r.target.cid if r.target is not None else None
            if self._rtarget[rid] is not None and cid is None and not moved[rid] and r.busy_s > 0:
                self._last.setdefault(rid, {})[("c", self._rtarget[rid] or 0)] = now[rid][1]
            self._rtarget[rid] = cid
            if keys[rid] is None:
                self._last.pop(rid, None)
            for key, ly in list(self._last.get(rid, {}).items()):        # 横の範囲を出たら忘れる
                at = w.pickers[key[1]].pos[1] if key[0] == "p" else ly
                if min(abs(now[rid][1] - at), abs(old[rid][1] - at)) > ru.band(rid) + EPS:   # 動く前も後も外
                    del self._last[rid][key]

        if ru.aisle:
            self._v1(w, t, now, old, moved, keys)
            self._v2_cars(w, t, now, keys)
            self._v3(w, t, pnow, old)
            self._v4_v5(w, t, now, moved, keys)
            self._v9(w, keys)
            self._v10(w, t)
        self._v6(w, t)
        for pid, p in enumerate(w.pickers):                              # V7
            if abs(sum(p.phase_s.values()) + p.credit_s - t) > 1e-6:
                self._note("V7", t, None, pid)
        for rid, r in enumerate(w.robots):       # 降ろし始め（相 IDLE）から荷役が終わるまで。途中で用が付いても数える
            left = self._unload.pop(rid, None)
            at = w.field.depot                   # cea15 F25-1: 拠点が動く世界では、今の場所
            at_depot = abs(now[rid][0] - at[0]) + abs(now[rid][1] - at[1]) <= 1e-6
            going = left is not None and r.busy_s < left
            if at_depot and r.busy_s > EPS and (r.phase is R.IDLE or going):
                self._unload[rid] = r.busy_s
        unloading = sorted(self._unload)
        if len(unloading) > ru.depot_spots:                              # V8
            self._note("V8", t, unloading[0], unloading[1])

        self._rmoved = moved
        self._rpos, self._ppos = list(now), list(pnow)
        self._pphase = [p.phase for p in w.pickers]
        self._pst = [(p.pos[0], p.pos[1], p.pick_left, p.crate_kg) for p in w.pickers]
        self._rkey = keys
        self._rbusy2 = self._rbusy
        self._rbusy = [r.busy_s for r in w.robots]
        self._pyield = [p.phase_s.get(P.YIELD, 0.0) for p in w.pickers]
        self._rserv = [r.serving for r in w.robots]
        self._rphase = [r.phase for r in w.robots]

    def _v1(self, w: "World", t: float, now: list[tuple[float, float]],
            old: list[tuple[float, float]], moved: list[bool], keys: list[int | None]) -> None:
        """V1 幅: 動いた台の、着いた所の横の組で (w3)(w7) が破れている。"""
        ru = self.rules
        for rid in range(len(w.robots)):
            k = keys[rid]
            if k is None or not moved[rid]:
                continue
            y, band, width = now[rid][1], ru.band(rid), ru.sizes[rid][0]
            _, _, who_all, ys_all = self._edges(w, k, y, band, set())
            extra, cars = self._extra(w, rid, k, ys_all, now)
            y0 = old[rid][1] if self._key(old[rid]) == k else y
            off = self._leaving(w, rid, k, y0, y, band, old)
            skip: set[Who] = set() if cars else self._exempt(w, rid, k, y0, y)
            left, right, who, ys = self._edges(w, k, y, band, skip)
            if skip and who_all:                 # 数えるだけ: 見ない相手を外したので、破れにならなかった
                la, ra, _, _ = self._edges(w, k, y, band, set())
                if not fits(ru, width, la, ra, extra) and (not who or fits(ru, width, left, right, extra)):
                    self.info["exempted"] = self.info.get("exempted", 0) + 1
            if who and not fits(ru, width, left, right, extra):
                mine = {num for (kind, num) in self._last.get(rid, {}) if kind == "p"}
                # V1b（V1 と重ならない）: 組の相手が全部、動き出した時にもう横にいて、台が離れていく人・箱
                away = not cars and all(name in off for name in who)
                for name in who:                 # V1h: 受け渡した相手へ、寄る向きに動いた（通り越しも）
                    kind = "V1b" if away else "V1h" if name in mine and not cars else "V1"
                    self._note(kind, t, rid, name)
                    if kind != "V1h":
                        self._pass(rid, name, away)
            here = set(who) if who and not fits(ru, width, left, right, extra) else set()
            for name, gone in self._crossed(w, rid, k, y0, y, old, now):   # 1 tick の間にまたいだ所で通れない組
                if name in here or name in self._passes.get(rid, {}):      # 着いた所か、前の tick に、もう数えた
                    continue
                mine = {num for (kind, num) in self._last.get(rid, {}) if kind == "p"}
                kind = "V1b" if gone else "V1h" if name in mine else "V1"
                self._note(kind, t, rid, name)
                if kind != "V1h":
                    self._pass(rid, name, gone)
            for pid in [p for p in self._passes.get(rid, {}) if p not in here
                        and (p not in who_all or isinstance(p, str))]:
                del self._passes[rid][pid]       # 横の範囲を出たら、次は別の 1 回

    def _crossed(self, w: "World", rid: int, k: int, y0: float, y1: float,
                 old: list[tuple[float, float]], now: list[tuple[float, float]]) -> list[tuple[Who, bool]]:
        """台が y0 → y1 へ動く間に、同時に横の範囲に入って (w3)(w7) が破れる組の相手（横にいる組が替わる所の
        間ごとに、その真ん中で見る）と、動き出した時にもう横にいた人・箱から離れる分（V1b）か。動く前の所で、もう破れて
        いる組は除く（前の tick に数えた。止まっていた台は、まだ数えていないので、離れる分として返す）。並ぶ台は、動く
        前も後も横にいる台だけ（同じ tick に、来る・去る台は、その瞬間に並んだか分からない）。"""
        ru = self.rules
        band, width = ru.band(rid), ru.sizes[rid][0]
        lo, hi = min(y0, y1), max(y0, y1)
        ys = [p.pos[1] for p in w.pickers if p.phase is not P.DONE and self._key(p.pos) == k]
        ys += [g.pos[1] for g in w.ground if self._key(g.pos) == k]
        cuts = [lo, *sorted(e for q in ys for e in (q - band, q + band) if lo < e < hi), hi]

        def bad(y: float) -> list[Who]:
            _, _, _, at = self._edges(w, k, y, band, set())
            before, after = self._extra(w, rid, k, at, old)[1], self._extra(w, rid, k, at, now)[1]
            cars = [q for q in after if q in before]
            extra = sum(ru.sizes[q][0] + ru.pass_gap for q in cars)
            left, right, who, _ = self._edges(w, k, y, band, set() if cars else skip)
            return who if who and not fits(ru, width, left, right, extra) else []

        skip = self._exempt(w, rid, k, y0, y1)
        first = set(bad(y0))
        at_y = self._where(w, k)
        out: dict[Who, bool] = {}
        for a, b in zip(cuts, cuts[1:]):
            if b - a > 1e-6:
                who = bad((a + b) / 2.0)
                gone = not self._rmoved[rid] and all(
                    q in first and (y0 - at_y[q]) * (y1 - y0) >= -EPS for q in who)
                if who and (gone or not set(who) <= first):
                    for name in who:
                        out.setdefault(name, gone)
        return list(out.items())

    def _pass(self, rid: int, name: Who, away: bool) -> None:
        """通る 1 回 × 相手 1 つの数（sim の n_forced と同じ数え方。人だけ）: V1b だけで終わった分は V1b_pass、
        V1 が 1 tick でも有れば V1_pass。"""
        if not isinstance(name, int):
            return
        book = self._passes.setdefault(rid, {})
        was = book.get(name)
        if was is None or (was and not away):
            if was:
                self.count["V1b_pass"] -= 1
            kind = "V1b_pass" if away else "V1_pass"
            self.count[kind] = self.count.get(kind, 0) + 1
            book[name] = away

    def _where(self, w: "World", k: int) -> dict[Who, float]:
        """通路 k にいる、終えていない人と箱の y。"""
        at: dict[Who, float] = {i: p.pos[1] for i, p in enumerate(w.pickers)
                                if p.phase is not P.DONE and self._key(p.pos) == k}
        at.update({f"c{g.cid}": g.pos[1] for g in w.ground if self._key(g.pos) == k})
        return at

    def _leaving(self, w: "World", rid: int, k: int, y0: float, y1: float, band: float,
                 old: list[tuple[float, float]]) -> set[Who]:
        """台が動き出した tick（前の tick に位置が変わらず、この tick に変わった）の初めの位置 y0 で、もう横の範囲に
        いた人・箱のうち、そこから台がずっと離れる向きに動いている物を返す（範囲を出る・台が止まる・近づく・通り越すまで）。"""
        at = self._where(w, k)
        if not self._rmoved[rid]:                # 動き出した tick
            self._beside[rid] = {name for name, q in at.items()
                                 if self._key(old[rid]) == k and abs(q - y0) <= band - EPS}
        keep: set[Who] = set()
        for name in self._beside.get(rid, set()):
            q = at.get(name)
            if (q is not None and abs(q - y1) <= band - EPS
                    and (y0 - q) * (y1 - q) >= -EPS and abs(y1 - q) > abs(y0 - q) + EPS):
                keep.add(name)
        self._beside[rid] = keep                 # 近づいた・通り越した人は忘れる（通り抜けた後の離れる分は V1）
        return set(keep)

    def _v2_cars(self, w: "World", t: float, now: list[tuple[float, float]],
                 keys: list[int | None]) -> None:
        """V2 台どうし。V2a: すれ違えない世界で同じ通路に 2 台。V2b: 並ぶ台が (w7) に収まらない。
        控えるのは組ごとに始まりの 1 回。続いた tick 数は count["V2a_ticks"]・["V2b_ticks"]。"""
        ru = self.rules
        seen: set[tuple[int, ...]] = set()
        by: dict[int, list[int]] = {}
        for rid, k in enumerate(keys):
            if k is not None:
                by.setdefault(k, []).append(rid)
        for rids in by.values():
            if len(rids) < 2:
                continue
            if ru.one_lane:
                grp = (-1, *rids)
                seen.add(grp)
                self.count["V2a_ticks"] = self.count.get("V2a_ticks", 0) + 1
                if grp not in self._v2:
                    self._note("V2a", t, rids[0], rids[1])
                continue
            for a in rids:
                # (h14) 足すのは、通路に沿った同じ点で同時に重なる台だけ: 台ごとの範囲 = 中心 ± (L ÷ 2 + 0.25)。
                # 重なりがいちばん多い点は、どれかの台の範囲の始まりにあるので、そこで数える（鎖にしない）
                x = now[a][1] - ru.sizes[a][1] / 2 - ru.pass_gap / 2
                row = [q for q in rids if q == a or (
                    now[q][1] - ru.sizes[q][1] / 2 - ru.pass_gap / 2 <= x + EPS
                    and x < now[q][1] + ru.sizes[q][1] / 2 + ru.pass_gap / 2 - EPS)]
                total = (2 * ru.side + sum(ru.sizes[q][0] for q in row)
                         + ru.pass_gap * (len(row) - 1))
                if len(row) >= 2 and total <= ru.pitch + EPS:
                    self.info["abreast_ok"] = self.info.get("abreast_ok", 0) + 1   # 数えるだけ: 並んで収まった
                if len(row) >= 2 and total > ru.pitch + EPS:
                    grp = tuple(sorted(row))
                    if grp not in seen:
                        self.count["V2b_ticks"] = self.count.get("V2b_ticks", 0) + 1
                    seen.add(grp)
                    if grp not in self._v2:
                        self._v2.add(grp)
                        self._note("V2b", t, grp[0], grp[1])
        self._v2 = seen

    def _v3(self, w: "World", t: float, pnow: list[tuple[float, float]],
            rold: list[tuple[float, float]]) -> None:
        """V3 人の歩き: 人が動いて、台（tick の初めの位置。人は台より先に動く）の横の範囲へ、
        寄っても 0.5 m 取れない形で新しく入った。V3in: もう中にいて、台の側へ歩いた（過ぎたも）。
        向かう相手（TO_PICKUP・並ぶ台なし）は、次の房が台の向こう側でなければ、0.5 m を取らずに近づいてよい。
        ただし、機体の真横（中心 ± L ÷ 2 の中）に入ったら、摘む人の体が入らない機体（P ÷ 2 − w ÷ 2 < 摘む人の端
        0.75）では破れ。次の房が台の向こう側の相手は、ほかの人と同じに見る（(p1)。起点の決め 2026-12-22）。"""
        ru = self.rules
        for pid, p in enumerate(w.pickers):
            a, b = self._ppos[pid], pnow[pid]
            if p.phase is P.DONE or abs(a[0] - b[0]) + abs(a[1] - b[1]) <= EPS:
                continue
            k = self._key(b)
            if k is None:
                continue
            for rid, r in enumerate(w.robots):
                if self._key(rold[rid]) != k:
                    continue
                ry, band = rold[rid][1], ru.band(rid)
                inside = abs(b[1] - ry) <= band - EPS
                was = self._key(a) == k and abs(a[1] - ry) <= band - EPS
                toward = was and (abs(b[1] - ry) < abs(a[1] - ry) - EPS
                                  or (a[1] - ry) * (b[1] - ry) < -EPS)
                if not inside or (was and not toward):
                    continue
                left, right, _, ys = self._edges(w, k, ry, band, set())
                extra, cars = self._extra(w, rid, k, ys, rold)
                if fits(ru, ru.sizes[rid][0], left, right, extra):
                    continue
                # 向かう相手は、tick の初めの控えで見る（位置も初めの rold。engine.step は、人の歩き → 配車 → 台の順
                # なので、人が歩いた時の相手は、初めの相手。判断と采配の決め 2026-12-23）
                serves = self._rserv[rid] == pid and self._rphase[rid] is R.TO_PICKUP
                if serves and not cars:
                    dest = p.seq[p.i].y if p.phase is P.MOVING and p.i < len(p.seq) else None
                    if p.phase is P.DEPOT_PUSH:   # cea15 F25-1: 拠点（手前の枕地）へ歩く・元の場所へ戻る
                        dest = w.depot_run.home[1] if w.depot_run.stage == "back" else 0.0
                    ref = a[1] if self._key(a) == k else b[1]
                    # 向かう相手（起点の決め 2026-12-22）: 歩く先が台の向こう側でなければ、0.5 m を取らずに
                    # 近づいてよい。機体の真横（中心 ± L ÷ 2）へは、摘む人の体が入る時（P ÷ 2 − w ÷ 2 ≥ 摘む人の
                    # 端）だけ。入らない機体では、機体の端の手前まで
                    wd, half = ru.sizes[rid][0], ru.sizes[rid][1] / 2
                    body_ok = ru.pitch / 2 - wd / 2 >= ru.e_work - EPS
                    near = dest is None or (dest - ry) * (ref - ry) >= -EPS
                    if near and (body_ok or abs(b[1] - ry) >= half - EPS):
                        continue
                self._note("V3in" if was else "V3", t, rid, pid)

    def _v4_v5(self, w: "World", t: float, now: list[tuple[float, float]], moved: list[bool],
               keys: list[int | None]) -> None:
        """V4: 満杯前の相手へ向かう台が、相手の今の位置・次に摘む房・見込んだ場所を全部含む区間 ± 横の範囲の中で
        止まっている。
        数えない tick: 荷役の途中・終えた tick・その次の tick、(h6) で頼んだ人がどくのを待つ tick（横の範囲 + 0.5 m
        の人が、YIELD の秒を増やしながら、台から離れる向きに歩いた tick）。
        V4w（破れでない。必ず数を出す）: 同じ所で止まっているが、台が相手の先の側にいて、見込んだ場所の先の待つ所への
        道に、今、通れない組か台が在る tick（(h10) ①「待つ・頼むが要る間は、今いる所で待つ」）。_way_shut が見る。
        V5: 満杯前の相手を待って通路の中で止まっている台の、横の範囲 ± 0.5 m にいる相手でない人
        （PICKING・MOVING）が、位置・pick_left・crate_kg を変えずに hold_s 以上。
        V5r（読む物。(h10) の「ほかを待たせる時は、出て入り直しても相手を待たせない見込みの時だけ出る」）:
        V5 のうち、止め始めた時の「相手の箱の残り ÷ 摘む速さ」>「台から近い枕地までの道のり × 2 ÷ 速さ」の回。
        後ろは下の見積り（入口で待つ台・出る道で人が失う時間は入れていない）なので、書き手に訳を聞く。"""
        ru = self.rules
        live4: set[int] = set()
        live4w: set[int] = set()
        live5: set[tuple[int, int]] = set()
        for rid, r in enumerate(w.robots):
            k = keys[rid]
            if k is None or moved[rid] or r.phase is not R.TO_PICKUP or r.serving is None:
                continue
            if ru.wait_anywhere(rid):            # (h10) いつでも入って待つ機体は、待つ場所の決まりを当てない
                continue
            # 荷役（交換・積む）の途中・終えた tick と、その次の tick（土台の相の移りで、台がまだ走らされない）は、数えない
            if r.busy_s > EPS or self._rbusy[rid] > EPS or self._rbusy2[rid] > EPS:
                continue
            pr = w.pickers[r.serving]
            if pr.phase in (P.WAITING, P.EXCHANGING, P.DONE, P.DEPOT_PUSH):   # cea15 F25-1: 拠点を動かしに行った相手
                continue
            y, band = now[rid][1], ru.band(rid)
            # (h10)「相手がこれから摘む範囲」= 相手の今の位置・相手が次に摘む房・見込んだ場所を、全部含む区間
            j = pr.i if pr.phase is P.MOVING else pr.i + 1       # 歩く人の次の房は seq[i]。摘む人の seq[i] は、今の房
            nxt = (pr.seq[j].x, pr.seq[j].y) if j < len(pr.seq) else None
            ends = [q[1] for q in (pr.pos, nxt, r.goal) if q is not None and self._key(q) == k]
            # (h6) 頼んで、どくまで待つ間は、満杯を待つ場所ではない: 台の横の範囲（+ 0.5 m）の人が、この tick に、
            # 道を空ける秒（YIELD）を増やしながら、台から離れる向きに歩いた
            making_way = any(
                self._key(p.pos) == k and abs(p.pos[1] - y) <= band + 0.5 + EPS
                and p.phase_s.get(P.YIELD, 0.0) > self._pyield[pid] + EPS
                and abs(p.pos[1] - y) > abs(self._pst[pid][1] - y) + EPS
                for pid, p in enumerate(w.pickers))
            if not making_way and ends and min(ends) - band - EPS <= y <= max(ends) + band + EPS:
                shut = self._way_shut(w, rid, k, now, ends)
                if shut:
                    live4w.add(rid)
                    self._v4w.setdefault(rid, _Run(t - self.dt, shut=shut)).n += 1
                    self._v4wpid[rid] = r.serving
                    self.v4w_ticks += 1
                else:
                    live4.add(rid)
                    run = self._v4.setdefault(rid, _Run(t - self.dt))
                    run.n += 1
                    self._v4pid[rid] = r.serving
                    self.v4_ticks += 1
            for pid, p in enumerate(w.pickers):
                if pid == r.serving or p.phase not in (P.PICKING, P.MOVING):
                    continue
                if self._key(p.pos) != k or abs(p.pos[1] - y) > band + 0.5 + EPS:
                    continue
                if (p.pos[0], p.pos[1], p.pick_left, p.crate_kg) != self._pst[pid]:
                    continue
                live5.add((rid, pid))
                if (rid, pid) not in self._v5:
                    rate = pr.rate_kg_s
                    fill = (w.box_kg - pr.crate_kg) / rate if rate > 0 else float("inf")
                    back = 2 * min(y, ru.height - y) / ru.speed
                    self._v5[(rid, pid)] = _Run(t - self.dt, 0, fill, back)
                self._v5[(rid, pid)].n += 1
        for rid in [q for q in self._v4 if q not in live4]:
            run = self._v4.pop(rid)
            self._close4(run, rid, self._v4pid.get(rid))
        for rid in [q for q in self._v4w if q not in live4w]:
            self._close4w(self._v4w.pop(rid), rid, self._v4wpid.get(rid))
        for key in [q for q in self._v5 if q not in live5]:
            self._close5(self._v5.pop(key), key)

    def _close4(self, run: _Run, rid: int, pid: int | None) -> None:
        s = run.n * self.dt
        self.v4_longest_s = max(self.v4_longest_s, s)
        self.v4_eps.append((s, run.t0, rid, -1 if pid is None else pid))

    def _close4w(self, run: _Run, rid: int, pid: int | None) -> None:
        s = run.n * self.dt
        self.v4w_longest_s = max(self.v4w_longest_s, s)
        self.v4w_eps.append((s, run.t0, rid, -1 if pid is None else pid, run.shut))

    def _way_shut(self, w: "World", rid: int, k: int, now: list[tuple[float, float]], ends: list[float]) -> Shut:
        """(h10) ① の台で、待つ所への道に、今、通れない組か、並べない台が在れば、そのふさいでいる物（初めの所の組の全部）と y。
        無ければ空。位置・幅・箱だけから数える。
        ends は、相手がこれから摘む範囲の y。待つ所 = 範囲の先の端 + 横の範囲 + 0.05 m（通路の端まで）。相手の摘み終えた側に
        いる台・摘む向きが分からない時は空（V4 のまま）。
        - 通れない組: 道のどこかで、横の範囲に同時に入る人（寄った端）・箱と、そこに並ぶ台で、(w3)(w7) が破れる。(h1) の
          見ない相手は除く（並ぶ台がいなければ。向かう相手は数える: この道は、相手の手前か真横で終わらない）。今もう横にいる人だけの組で、みな後ろか真横なら、離れるだけなので除く（V1b と同じ）。
        - 並べない台: 先にいる台と、道の途中で、(h14) の同じ点に重なる台の全幅の和が、畝間に収まらない。"""
        ru = self.rules
        r = w.robots[rid]
        p = w.pickers[r.serving or 0]
        y, band, width = now[rid][1], ru.band(rid), ru.sizes[rid][0]
        rows = [b.y for b in p.seq[p.i:] if self._key((b.x, b.y)) == k]
        if r.goal is not None and self._key(r.goal) == k:
            rows.append(r.goal[1])
        far = max(rows, key=lambda q: abs(q - p.pos[1]), default=p.pos[1])
        if abs(far - p.pos[1]) <= EPS:
            return []
        d = 1.0 if far > p.pos[1] else -1.0
        tip, rear = (max(ends), min(ends)) if d > 0 else (min(ends), max(ends))
        spot = min(max(tip + d * (band + 0.05), 0.0), ru.height)
        if d * (y - rear) < -EPS or d * (spot - y) <= EPS:
            return []
        lo, hi = min(y, spot), max(y, spot)
        skip = self._exempt(w, rid, k, y, spot) - {r.serving}   # この道は、いつも相手の先で終わる（手前・真横でない）
        beside = {i for i, q in enumerate(w.pickers) if q.phase is not P.DONE and self._key(q.pos) == k
                  and abs(q.pos[1] - y) <= band - EPS and d * (y - q.pos[1]) >= -EPS}
        at = [q.pos[1] for q in w.pickers if q.phase is not P.DONE and self._key(q.pos) == k]
        at += [g.pos[1] for g in w.ground if self._key(g.pos) == k]
        cuts = [lo, *sorted(e for q in at for e in (q - band, q + band) if lo < e < hi), hi]
        for a, b in list(zip(cuts, cuts[1:]))[::1 if d > 0 else -1]:   # 台に近い所から
            if b - a <= 1e-6:
                continue
            m = (a + b) / 2.0
            _, _, _, ys = self._edges(w, k, m, band, set())
            extra, cars = self._extra(w, rid, k, ys, now)
            left, right, who, ys = self._edges(w, k, m, band, set() if cars else skip)
            if who and not set(who) <= beside and not fits(ru, width, left, right, extra):
                return ([(q if isinstance(q, str) else f"p{q}", round(yy, 3)) for q, yy in zip(who, ys)]
                        + [(f"r{q}", round(now[q][1], 3)) for q in cars])
        half = {q: ru.sizes[q][1] / 2 + ru.pass_gap / 2 for q in range(len(w.robots))}
        cars = [q for q in half if q != rid and self._key(now[q]) == k and d * (now[q][1] - y) > EPS
                and lo - half[rid] < now[q][1] + half[q] - EPS and now[q][1] - half[q] + EPS < hi + half[rid]]
        for a in cars:                           # 重なりがいちばん多い点は、どれかの台の範囲の始まりに在る
            x = now[a][1] - half[a]
            row = [q for q in cars if now[q][1] - half[q] <= x + EPS and x < now[q][1] + half[q] - EPS]
            if 2 * ru.side + width + sum(ru.sizes[q][0] + ru.pass_gap for q in row) > ru.pitch + EPS:
                return [(f"r{q}", round(now[q][1], 3)) for q in row]
        return []

    def _close5(self, run: _Run, key: tuple[int, int]) -> None:
        s = run.n * self.dt
        if s >= self.rules.hold_s - EPS:
            self.v5_n += 1
            self.v5_longest_s = max(self.v5_longest_s, s)
            self.v5_eps.append((s, run.t0, key[0], key[1], round(run.fill_s, 1), round(run.back_s, 1)))
            self._note("V5", run.t0, key[0], key[1])
            if run.fill_s > run.back_s:          # 読む物: 出て入り直しても間に合う見込みなのに、出なかった
                self._note("V5r", run.t0, key[0], key[1])

    def _v6(self, w: "World", t: float) -> None:
        """V6 詰まり: 摘んだ量（Σ 手放した量 + 箱の中身）も、届いた量も、stall_s を超えて進まない。"""
        prog = (sum(p.carried_kg + p.crate_kg for p in w.pickers), w.delivered_kg)
        if prog != self._prog:
            self._prog, self._t_prog = prog, t
        elif t - self._t_prog > self.rules.stall_s and not self.stalled:
            self.stalled = True
            self._note("V6", t, None, None)

    def _v10(self, w: "World", t: float) -> None:
        """V10 枕地の箱（(p3)）: 枕地に新しく置かれた箱が、置ける条件（Rules.crate_on_headland）を満たし、置いた人の
        畝の真ん中・枕地の線ちょうどに有るか。置かれた tick に 1 回見る。"""
        ru = self.rules
        for g in w.ground:
            if g.cid in self._crates:
                continue
            self._crates.add(g.cid)
            x, y = g.pos
            if EPS < y < ru.height - EPS:
                continue
            self.info["headland_crates"] = self.info.get("headland_crates", 0) + 1
            row = (w.pickers[g.pid].pos[0] // ru.pitch + 0.5) * ru.pitch     # 通路の中心は k·P、畝は (k + 0.5)·P
            line = min(abs(y), abs(y - ru.height)) <= 1e-6
            if not (ru.crate_on_headland and line and abs(x - row) <= 1e-6):
                self._note("V10", t, None, f"c{g.cid}")

    def _v9(self, w: "World", keys: list[int | None]) -> None:
        """V9: 同じ用事（相・相手・向かう箱）のまま、同じ通路に入った回数の最大。"""
        for rid, r in enumerate(w.robots):
            job = (r.phase.name, r.serving, r.target.cid if r.target is not None else None)
            cur = self._job.get(rid)
            if cur is None or cur[0] != job:
                cur = self._job[rid] = (job, {})
            k = keys[rid]
            if k is not None and self._rkey[rid] != k:
                cur[1][k] = cur[1].get(k, 0) + 1
                self.v9_max = max(self.v9_max, cur[1][k])
                if cur[1][k] > 3:
                    self.v9_over.append((rid, str(job), k, cur[1][k]))

    def finish(self, w: "World") -> None:
        """終わりに、続いたままの V4・V4w・V5 を閉じる。"""
        for rid, run in list(self._v4.items()):
            self._close4(run, rid, self._v4pid.get(rid))
        for rid, run in list(self._v4w.items()):
            self._close4w(run, rid, self._v4wpid.get(rid))
        for key, run in list(self._v5.items()):
            self._close5(run, key)
        self._v4.clear()
        self._v4w.clear()
        self._v5.clear()

    def summary(self) -> dict[str, object]:
        """種類ごとの数・最長・最初の 5 件（種類, 時刻, 台, 人）。V9 は最大と、3 を超えた一覧。"""
        kinds = ("V1", "V1b", "V1h", "V2a", "V2b", "V3", "V3in", "V5", "V5r", "V6", "V7", "V8", "V10")
        out: dict[str, object] = {k: self.count.get(k, 0) for k in kinds}
        out.update(V1_pass=self.count.get("V1_pass", 0), V1b_pass=self.count.get("V1b_pass", 0),
                   V2a_ticks=self.count.get("V2a_ticks", 0), V2b_ticks=self.count.get("V2b_ticks", 0),
                   V4_ticks=self.v4_ticks, V4_longest_s=self.v4_longest_s,
                   V4w_ticks=self.v4w_ticks, V4w_longest_s=self.v4w_longest_s, V5_n=self.v5_n,
                   V5_longest_s=self.v5_longest_s, V9_max=self.v9_max, V9_over=self.v9_over[:5],
                   stalled=self.stalled, info=dict(self.info))
        first: dict[str, list[tuple[object, ...]]] = {}
        for v in self.viol:
            if len(first.setdefault(v[0], [])) < 5:
                first[v[0]].append(v)
        first["V4"] = [("V4", t0, rid, pid) for _, t0, rid, pid in self.v4_eps[:5]]
        first["V4w"] = [("V4w", t0, rid, pid, shut) for _, t0, rid, pid, shut in self.v4w_eps[:5]]
        out["first"] = first
        return out
