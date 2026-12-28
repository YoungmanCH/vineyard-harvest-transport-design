"""record.py のテスト（要件 (m1)(m2)(p2)）。期待値は手計算（各テストの docstring に式と数字）。"""
from __future__ import annotations

from src.sim_rt.traffic.est import record as rec


def test_columns_27() -> None:
    """(m1) 3 + 2 × 4（入口・人箱・台・拠点）+ 2 + 2 + 2 + 2 + 3 + 3 + 2 = 27 列。重なり無し。"""
    assert len(rec.COLUMNS) == 27
    assert len(set(rec.COLUMNS)) == 27
    assert rec.COLUMNS[0] == "vehicle_width_m" and rec.COLUMNS[-1] == "stalled"


def test_block_count() -> None:
    """初めて（None）→ 1。続けて止められた（0）→ 0。歩けた tick 1・2 → 同じ 1 回（0）。3 → 新しい 1 回。

    2 は ⌈0.5 ÷ (0.79 − 0.5)⌉ = ⌈1.724…⌉。
    """
    assert rec.block_count(None, 2) == 1
    assert rec.block_count(0, 2) == 0
    assert rec.block_count(1, 2) == 0
    assert rec.block_count(2, 2) == 0
    assert rec.block_count(3, 2) == 1


def test_lost_phase() -> None:
    """ロボットを待っている人は「待ち」のまま。そのほかは「よける」。"""
    assert rec.lost_phase(True) == "wait"
    assert rec.lost_phase(False) == "yield"


def test_make_way_count() -> None:
    """頼まれて歩き始めた時に 1。戻り終える前にまた頼まれても 0。頼まれていなければ 0。"""
    assert rec.make_way_count(True, False) == 1
    assert rec.make_way_count(True, True) == 0
    assert rec.make_way_count(False, False) == 0


def test_route_column_detour() -> None:
    """土台の入口 (3, 0)。枕地にいる台（aisle = None）。行き先が同じ間、入口ごとに 1 回（決め A）。

    土台を選ぶ → None。初めて (3, 1) → n_detour。次の tick も (3, 1)（もう選んだ）→ None。(4, 0) → n_detour。
    (3, 1) → 土台 → (3, 1) は、n_detour・None・None（合わせて 1 回）。
    """
    base = (3, 0)
    assert rec.route_column(base, (3, 0), set(), None, None, False, False, {}) is None
    assert rec.route_column(base, (3, 1), set(), None, None, False, False, {}) == "n_detour"
    assert rec.route_column(base, (3, 1), {(3, 1)}, None, None, False, False, {}) is None
    assert rec.route_column(base, (4, 0), {(3, 1)}, None, None, False, False, {}) == "n_detour"
    seen: set[tuple[int, int]] = set()
    got = []
    for g in [(3, 1), (3, 0), (3, 1)]:
        got.append(rec.route_column(base, g, seen, None, None, False, False, {}))
        seen.add(g)
    assert got == ["n_detour", None, None]


def test_retreat_column() -> None:
    """向きを変えた・まだ数えていない時だけ数える。

    人: 用を済ませた相手が組にいない → n_retreat、いる → n_retreat_served。
    箱だけの後退: 同じ分け。ほかの台のための後退: いつも n_retreat。
    向きを変えていない（前からその向き）→ None（遠回りの側）。この通路でもう数えた → None。
    """
    assert rec.retreat_column("person", True, False, False) == "n_retreat"
    assert rec.retreat_column("person", True, False, True) == "n_retreat_served"
    assert rec.retreat_column("crate", True, False, False) == "n_retreat"
    assert rec.retreat_column("crate", True, False, True) == "n_retreat_served"
    assert rec.retreat_column("vehicle", True, False, False) == "n_retreat"
    assert rec.retreat_column("vehicle", True, False, True) == "n_retreat"
    assert rec.retreat_column("person", False, False, True) is None
    assert rec.retreat_column("person", True, True, False) is None


def test_walked_next_picking_ticks() -> None:
    """決め ①: 止められる → 1 tick 歩く → 摘む 3 tick → 1 tick 歩く → また止められる。

    歩けた tick は 0 → 1 →（摘む間は 1 のまま）→ 2。2 ≤ 2 なので同じ 1 回（足す 0）。回数は合わせて 1。
    もう 1 tick 歩いていれば 3 > 2 で、新しい 1 回（合わせて 2）。まだ止められていない人は None のまま。
    """
    n = rec.block_count(None, 2)
    w = rec.walked_next(None, True, False)
    assert (n, w) == (1, 0)
    w = rec.walked_next(w, False, True)
    for _ in range(3):
        w = rec.walked_next(w, False, False)
    assert w == 1
    w = rec.walked_next(w, False, True)
    assert w == 2
    assert n + rec.block_count(w, 2) == 1
    assert n + rec.block_count(rec.walked_next(w, False, True), 2) == 2
    assert rec.walked_next(None, False, True) is None


def test_make_way_seconds_waiting_robot() -> None:
    """決め ②: ロボットを待っている人が道を空けた 12 s は列に足さない（0）。回数は 1。そのほかは 12 s。"""
    assert rec.make_way_seconds(12.0, True) == 0.0
    assert rec.make_way_count(True, False) == 1
    assert rec.make_way_seconds(12.0, False) == 12.0


def test_retreat_backout_once_per_aisle() -> None:
    """決め ④: 箱だけ・ほかの台のための後退も、行き先が同じ間、通路ごとに 1 回。

    同じ通路で 2 度め（counted_here）→ None。別の通路（まだ数えていない）→ n_retreat。
    """
    assert rec.retreat_column("crate", True, True, False) is None
    assert rec.retreat_column("crate", True, True, True) is None
    assert rec.retreat_column("vehicle", True, True, False) is None
    assert rec.retreat_column("vehicle", True, False, False) == "n_retreat"


def test_turn_back_is_not_detour() -> None:
    """引き返しは、遠回りには数えない（(m1)）。通路 3 の中。土台の出口 (3, 0)、選んだ出口 (3, 1)。

    呼ぶ側は事実だけを渡し、どの列かは route_column の中で決まる。
    1 度め（人のために失う時間・向きを変えた）: n_retreat の 1 回だけ（遠回りは足さない）。
    用を済ませた相手が組にいれば n_retreat_served。
    同じ通路で 2 度め（retreats に通路 3）: None（引き返しも遠回りも 0）。
    引き返した通路の中を、そのまま出口へ進む次の tick（向きは変えていない）: None。
    向きを変えていない台（前からその向き。retreats は空）: n_detour の 1 回。
    失う時間が無いのに反対へ出る道を選んだ台（cause = None）: n_detour。
    """
    base, chosen = (3, 0), (3, 1)
    assert rec.route_column(base, chosen, set(), 3, "person", True, False, {}) == "n_retreat"
    assert rec.route_column(base, chosen, set(), 3, "person", True, True, {}) == "n_retreat_served"
    done: dict[int, rec.Cause] = {3: "person"}
    assert rec.route_column(base, chosen, set(), 3, "person", True, False, done) is None
    assert rec.route_column(base, chosen, set(), 3, "person", False, False, done) is None
    assert rec.route_column(base, chosen, set(), 3, "person", False, False, {}) == "n_detour"
    assert rec.route_column(base, chosen, set(), 3, None, True, False, {}) == "n_detour"


def test_backout_then_no_detour() -> None:
    """ほかの台・箱だけのための後退: 通路 3 で n_retreat の 1 回。

    後退で枕地へ出た後（aisle = None）に、同じ行き先のまま、土台と違う入口 (4, 1) を選ぶ → None。
    人のための引き返しの後に、枕地で、土台と違う入口を新しく選ぶ → n_detour（後退ではないので数える）。
    """
    assert rec.route_column((3, 1), (3, 0), set(), 3, "vehicle", True, True, {}) == "n_retreat"
    assert rec.route_column((3, 1), (3, 0), set(), 3, "crate", True, False, {}) == "n_retreat"
    for cause in ("vehicle", "crate"):
        done: dict[int, rec.Cause] = {3: cause}
        assert rec.route_column((4, 0), (4, 1), set(), None, None, False, False, done) is None
    person: dict[int, rec.Cause] = {3: "person"}
    assert rec.route_column((4, 0), (4, 1), set(), None, None, False, False, person) == "n_detour"


def test_retreat_once_across_causes() -> None:
    """決め B: 通路ごとに 1 回は、原因をまたぐ。人のための引き返しを数えた通路で、台のための後退 → None。

    列は、初めに数えた時の原因で 1 つ: 初めが人・用を済ませた相手あり → n_retreat_served の 1 回だけ。
    """
    first = rec.retreat_column("person", True, False, True)
    second = rec.retreat_column("vehicle", True, first is not None, False)
    third = rec.retreat_column("crate", True, True, False)
    assert (first, second, third) == ("n_retreat_served", None, None)
