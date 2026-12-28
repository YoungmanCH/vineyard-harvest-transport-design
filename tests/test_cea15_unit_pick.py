"""pick（選ぶ所 1 つ）の確かめ。期待値は、決まりの文（pick の docstring の 1〜6）から手で出した物。"""
from __future__ import annotations

import math

import pytest

from src.sim_rt.traffic.est.pick import ASK, DETOUR, WAIT, Cand, pick

INF = math.inf


def test_smallest_estimate_wins():
    # 土台 60 + 待つ 20 = 80、回る 75、頼む 60 + 5 + 3 × 1.0 = 68 → 頼む
    c = [Cand("base", WAIT, 80.0, 20.0, base=True), Cand("round", DETOUR, 75.0, 0.0),
         Cand("ask", ASK, 68.0, 8.0)]
    assert pick(c).key == "ask"


def test_base_way_without_loss_is_taken_without_comparing():
    # 土台の道に失う時間が無ければ、ほかがもっと小さくても土台（比べない）
    c = [Cand("round", DETOUR, 50.0, 0.0), Cand("base", WAIT, 60.0, 0.0, base=True)]
    assert pick(c).key == "base"


def test_base_way_with_loss_is_compared():
    c = [Cand("round", DETOUR, 50.0, 0.0), Cand("base", WAIT, 60.0, 0.5, base=True)]
    assert pick(c).key == "round"


def test_tie_keeps_what_is_being_done():
    # 80.0000004 と 80.0 は、1e-6 s に丸めると同じ → 今やっている「頼む」を続ける
    c = [Cand("base", WAIT, 80.0, 20.0, base=True), Cand("ask", ASK, 80.0000004, 20.0)]
    assert pick(c, current="ask").key == "ask"
    assert pick(c, current="base").key == "base"


def test_tie_without_current_is_wait_then_detour_then_ask():
    a, d, w = Cand("a", ASK, 80.0, 5.0), Cand("d", DETOUR, 80.0, 5.0), Cand("w", WAIT, 80.0, 5.0)
    assert pick([a, d, w]).key == "w"
    assert pick([a, d]).key == "d"
    # current が、同じ見込みの中に無ければ、順で決める
    assert pick([a, d, w, Cand("far", DETOUR, 90.0, 5.0)], current="far").key == "w"


def test_tie_of_the_same_kind_takes_the_first_listed():
    # 作り手が、近い枕地を先に並べる（(h10)「通路の中から出る時は、近い枕地」）
    c = [Cand("near", DETOUR, 40.0, 1.0), Cand("far", DETOUR, 40.0, 1.0)]
    assert pick(c).key == "near"
    assert pick(list(reversed(c))).key == "far"


def test_difference_above_rounding_is_not_a_tie():
    # 0.000002 s の差は、丸めても残る → current でも続けない
    c = [Cand("w", WAIT, 80.000002, 5.0), Cand("a", ASK, 80.0, 5.0)]
    assert pick(c, current="w").key == "a"


def test_committed_is_kept_while_it_can_be_chosen():
    # 頼んだ後に、待つ方が短くなっても、選び直さない（待つ 10 < 頼む 15）
    c = [Cand("w", WAIT, 10.0, 10.0, base=True), Cand("a", ASK, 15.0, 15.0)]
    assert pick(c, current="a", committed="a").key == "a"
    # 土台の道の失う時間が 0 になっても、続ける
    c = [Cand("w", WAIT, 10.0, 0.0, base=True), Cand("a", ASK, 15.0, 15.0)]
    assert pick(c, current="a", committed="a").key == "a"


def test_committed_that_cannot_be_chosen_is_dropped():
    # 頼めなくなった（∞）時は、ほかから選ぶ
    c = [Cand("w", WAIT, 30.0, 30.0, base=True), Cand("a", ASK, INF, INF)]
    assert pick(c, current="a", committed="a").key == "w"
    # 続けると決めた候補が、もう並びに無い時も
    assert pick([Cand("w", WAIT, 30.0, 30.0, base=True)], committed="gone").key == "w"


def test_nothing_can_be_chosen_keeps_the_current():
    c = [Cand("base", WAIT, INF, INF, base=True), Cand("round", DETOUR, INF, INF)]
    assert pick(c, current="round").key == "round"
    assert pick(c).key == "base"                     # 今やっている事が無ければ、土台の道
    assert pick(c, current="gone").key == "base"
    # 土台の付かない並び（満杯前の台の止まる所）は、並びの先
    assert pick([Cand("x", WAIT, INF), Cand("y", DETOUR, INF)]).key == "x"


def test_base_way_that_cannot_be_taken_is_not_forced():
    # 土台の道が ∞（通れない）で、失う時間の欄が 0 でも、土台にしない
    c = [Cand("base", WAIT, INF, 0.0, base=True), Cand("round", DETOUR, 90.0, 0.0)]
    assert pick(c).key == "round"


def test_candidates_without_base_are_just_compared():
    # 満杯前の台: 入口で待つ max(200, 58.1) = 200、先で待つ 200 → 同じ。今やっている「入口で待つ」
    c = [Cand("beyond", WAIT, 200.0), Cand("gate", WAIT, 200.0), Cand("round", DETOUR, 200.0)]
    assert pick(c, current="gate").key == "gate"
    assert pick(c).key == "beyond"


def test_bad_input():
    with pytest.raises(ValueError):
        pick([])
    with pytest.raises(ValueError):
        pick([Cand("x", "stay", 1.0)])


# ===== 決まりの分かれ道の表（1 行 = 1 つの分かれ道。期待は、決まりの文 1〜6 から手で出した） =====
# 候補は (key, kind, cost_s, loss_s, base)。B = 土台の道、R = 回る、A = 頼む。
_B0 = ("B", WAIT, 60.0, 0.0, True)       # 土台の道。失う時間なし
_B20 = ("B", WAIT, 80.0, 20.0, True)     # 土台の道。待つ 20 s
_BINF = ("B", WAIT, INF, INF, True)      # 土台の道。待っても解けない
_R75 = ("R", DETOUR, 75.0, 0.0, False)
_R80 = ("R", DETOUR, 80.0, 0.0, False)
_RINF = ("R", DETOUR, INF, INF, False)
_A68 = ("A", ASK, 68.0, 8.0, False)
_A80 = ("A", ASK, 80.0, 20.0, False)
_A90 = ("A", ASK, 90.0, 30.0, False)
_AINF = ("A", ASK, INF, INF, False)

_TABLE = [
    # 決まり 1: 続けると決めた候補が、選べる間はそれ
    ("1 頼んだ後、土台に失う時間が無くなっても続ける", [_B0, _R75, _A90], "A", "A", "A"),
    ("1 頼んだ後、ほかが小さくても続ける（75 < 90）", [_B20, _R75, _A90], "A", "A", "A"),
    ("1 出ると決めた後も同じ（回るを続ける）", [_B0, _R80, _A68], "R", "R", "R"),
    ("1 続けると決めた候補が ∞ → 外して、土台に失う時間なし → 土台", [_B0, _R75, _AINF], "A", "A", "B"),
    ("1 続けると決めた候補が ∞ → 外して、小さい方（75 < 80）", [_B20, _R75, _AINF], "A", "A", "R"),
    ("1 続けると決めた候補が並びに無い → 外して、小さい方（68）", [_B20, _R75, _A68], None, "gone", "A"),
    # 決まり 2: 土台の道に失う時間が無ければ、比べずに土台
    ("2 土台 60・失う時間 0 → もっと小さい物が無くても有っても土台", [_B0, _R75, _A68], None, None, "B"),
    ("2 今やっている事が回るでも、土台に失う時間が無ければ土台", [_B0, _R75], "R", None, "B"),
    ("2 土台に失う時間が有る → 比べる（75 < 80）", [_B20, _R75], None, None, "R"),
    # 決まり 3: いちばん小さい見込み
    ("3 80・75・68 → 頼む", [_B20, _R75, _A68], None, None, "A"),
    ("3 今やっている事より小さい物が有れば替える（68 < 80）", [_B20, _A68], "B", None, "A"),
    ("3 選べない物（∞）は選ばない（80 < ∞）", [_B20, _RINF, _AINF], None, None, "B"),
    ("3 土台が ∞・回る 75 → 回る", [_BINF, _R75, _A90], None, None, "R"),
    # 決まり 4: 同じ見込みなら、今やっている事
    ("4 待つ 80 = 頼む 80、今は頼む → 頼む", [_B20, _A80], "A", None, "A"),
    ("4 待つ 80 = 回る 80 = 頼む 80、今は回る → 回る", [_B20, _R80, _A80], "R", None, "R"),
    ("4 今やっている事が、同じ見込みの中に無い（90）→ 順で決める", [_B20, _R80, _A90], "A", None, "B"),
    # 決まり 5: 待つ → 回る → 頼む
    ("5 待つ 80 = 回る 80 = 頼む 80 → 待つ", [_A80, _R80, _B20], None, None, "B"),
    ("5 回る 80 = 頼む 80（待つは ∞）→ 回る", [_A80, _R80, _BINF], None, None, "R"),
    # 決まり 6: どれも選べない
    ("6 みな ∞、今は回る → 回るのまま", [_BINF, _RINF, _AINF], "R", None, "R"),
    ("6 みな ∞、今やっている事が無い → 土台の道", [_RINF, _BINF, _AINF], None, None, "B"),
    ("6 みな ∞、続けると決めた頼むも ∞、今は頼む → 頼むのまま", [_BINF, _AINF], "A", "A", "A"),
]


@pytest.mark.parametrize("name,rows,current,committed,want", _TABLE, ids=[t[0] for t in _TABLE])
def test_rule_table(name, rows, current, committed, want):
    assert pick([Cand(*r) for r in rows], current, committed).key == want


# ===== d5 が挙げた、表に無かった組（期待は、決まりの文から手で出した） =====
def test_committed_wins_over_a_different_current():
    c = [Cand("B", WAIT, 80.0, 20.0, True), Cand("R", DETOUR, 75.0), Cand("A", ASK, 90.0, 30.0)]
    assert pick(c, current="R", committed="A").key == "A"          # 決まり 1 が先


def test_committed_and_everything_else_cannot_be_chosen():
    c = [Cand("B", WAIT, INF, INF, True), Cand("R", DETOUR, INF, INF), Cand("A", ASK, INF, INF)]
    assert pick(c, committed="A").key == "B"                       # 決まり 6: 今やっている事が無い → 土台
    assert pick(c, current="R", committed="A").key == "R"          # 決まり 6: 今やっている事


def test_current_that_cannot_be_chosen_is_not_kept_when_others_can():
    c = [Cand("B", WAIT, 80.0, 20.0, True), Cand("A", ASK, INF, INF)]
    assert pick(c, current="A").key == "B"


def test_base_way_opened_into_wait_and_ask():
    # 土台の折れ線に通れない組: 待つ 80（失う 20）・頼む 68（失う 8）。どちらも土台。失う時間 0 の物が無い → 比べる
    c = [Cand("Bw", WAIT, 80.0, 20.0, True), Cand("Ba", ASK, 68.0, 8.0, True), Cand("R", DETOUR, 75.0)]
    assert pick(c).key == "Ba"
    # みな ∞ で、今やっている事が無い → 土台の先の物（待つ）
    c = [Cand("R", DETOUR, INF, INF), Cand("Bw", WAIT, INF, INF, True), Cand("Ba", ASK, INF, INF, True)]
    assert pick(c).key == "Bw"


def test_base_loss_that_rounds_to_zero_counts_as_none():
    # 失う時間 4e-7 s は、1e-6 s に丸めると 0 → 比べずに土台
    c = [Cand("B", WAIT, 60.0000004, 4e-7, True), Cand("R", DETOUR, 50.0)]
    assert pick(c).key == "B"


def test_rounding_is_to_the_sixth_decimal_not_a_tolerance():
    # 79.9999996 → 80.000000、80.0000004 → 80.000000: 同じ → 今やっている事
    c = [Cand("w", WAIT, 79.9999996, 5.0), Cand("a", ASK, 80.0000004, 5.0)]
    assert pick(c, current="a").key == "a"
    # 80.0000004 → 80.000000、80.0000006 → 80.000001: 差は 2e-7 でも、丸めると違う → 小さい方
    c = [Cand("w", WAIT, 80.0000004, 5.0), Cand("a", ASK, 80.0000006, 5.0)]
    assert pick(c, current="a").key == "w"


def test_bad_candidates_are_refused():
    with pytest.raises(ValueError):
        pick([Cand("x", WAIT, 1.0), Cand("x", ASK, 1.0)])           # 同じ key
    with pytest.raises(ValueError):
        pick([Cand("x", WAIT, math.nan)])                           # 数でない見込み


def test_free_base_candidates_tie_by_current_then_order() -> None:
    """土台の折れ線を待つ・頼むに開いた 2 つが、どちらも失う時間 0・同じ見込み 10.0 s の時（頼む相手が、
    ロボットを待って立つ人）: 今やっている事 → 待つ → 頼む の順（(h5) の「同じ時間の時」）。手で:
    今 = b_wait → b_wait。今なし → 待つ（並びの後ろでも）。今 = b_ask → b_ask。"""
    from src.sim_rt.traffic.est.pick import Cand, pick
    cs = [Cand("b_ask", "ask", 10.0, 0.0, base=True), Cand("b_wait", "wait", 10.0, 0.0, base=True)]
    assert pick(cs, "b_wait", None).key == "b_wait"
    assert pick(cs, None, None).key == "b_wait"
    assert pick(cs, "b_ask", None).key == "b_ask"


def test_all_infinite_without_current_takes_base_by_order() -> None:
    """みな ∞ で、今やっている事が無い時: 土台の道。土台が待つ・頼むの 2 つなら、待つ（並びの後ろでも）。"""
    import math
    from src.sim_rt.traffic.est.pick import Cand, pick
    cs = [Cand("d", "detour", math.inf), Cand("b_ask", "ask", math.inf, math.inf, base=True),
          Cand("b_wait", "wait", math.inf, math.inf, base=True)]
    assert pick(cs, None, None).key == "b_wait"
    assert pick(cs, "d", None).key == "d"
