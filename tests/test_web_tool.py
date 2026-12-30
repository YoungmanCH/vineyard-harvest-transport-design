"""web/tool.py（ブラウザで動くページの計算）が、元の計算（model/validate.py の model_choice）と同じ設計を選ぶこと。ページは、シミュレーターの代わりに空のモジュールを使うので、別のプロセスで動かして比べる。"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "model"), str(ROOT / "web")) if p not in sys.path]
import run_final_a as A
import run_validation as RV
import tool
import validate as V

FIELDS = (4, 25, 71)                                   # 検証用 72 圃場のうち 3 つ（棚・横断できない棚・垣根）


def query(f):
    return dict(W=f.W, H=f.H, training=f.training, spacing=f.spacing, yield_kg_m2=f.yield_x * tool.BASE_YIELD[f.training], rate_kg_h=f.rate * 20)


def page(code: str, arg) -> object:
    """空のモジュールの側の値。"""
    run = f"import sys, json; sys.path[:0] = [{str(ROOT / 'web')!r}, {str(ROOT / 'model')!r}, {str(ROOT)!r}]; import tool; tool.stand_ins(); q = json.loads(sys.argv[1]); print(json.dumps({code}, default=float))"
    return json.loads(subprocess.run([sys.executable, "-B", "-c", run, json.dumps(arg)], capture_output=True, text=True, check=True, cwd="/").stdout)


def test_base_yield_is_the_one_of_the_experiments():
    assert tool.BASE_YIELD == {k: A.load_training(k).crop_yield for k in tool.BASE_YIELD}


def test_page_chooses_the_same_designs():
    fields = [RV.farms()[i] for i in FIELDS]
    assert {f.training for f in fields} == set(tool.BASE_YIELD)
    keys = [(f, d, v.kappa, v.body) for f in fields for d in A.designs() for v in A.loads(d, A.Var("new0")) if A.runs(f, d, v)]
    want = V.model_choice(keys)
    got = page("[[tool.evaluate(dict(x, fee=s))['best']['design'] for s in (50, 100, 200, 300, 500, 1000)] for x in q]", [query(f) for f in fields])
    for f, designs in zip(fields, got):
        for s, x in zip(V.FEES, designs):
            kind, d, k = want[f, s]
            assert x == [d.way, d.crate, d.N, d.R, d.depot, k], (V.name(f), s)


def test_outside_of_the_checked_range_gives_no_value():
    assert page("tool.evaluate(q)", dict(W=300)) == {"outside": {"W": [40, 200]}}
    assert page("tool.evaluate(q)", dict(W=40, spacing=4.0, crew="all", people=11)) == {"outside": {"people": [1, 10]}}


def test_fee_limit_is_the_formula_with_the_shown_numbers():
    r = page("tool.evaluate(q)", dict(yield_kg_m2=2.56, people=5, crew="all"))["limit"]
    assert abs(r["fee"] - 1177.0 * (r["without"]["person_h"] - r["robot"]["person_h"]) / r["robot"]["machine_h"]) < 1e-6
    assert r["robot"]["machine_h"] == r["robot"]["machines"] * r["robot"]["hours"]


def test_short_crew_counts_the_grapes_left():
    r = page("tool.evaluate(q)", dict(H=150, rate_kg_h=170, people=4, crew="all", due_h=40, price=100))["short"]
    old = r["without"]
    assert old["hours"] > 40 > r["robot"]["hours"] and abs(r["left_kg"] - 24000 * (1 - 40 / old["hours"])) < 1e-6
    assert abs(r["fee"] - (r["left_kg"] * 100 + 1177 * (r["person_h0"] - r["robot"]["person_h"])) / r["robot"]["machine_h"]) < 1e-6


BIG = dict(W=100, H=150, people=8, crew="all")                                      # 1.5 ha: 置き場を移す形も候補に入る


def test_the_currency_does_not_change_the_design():
    yen = dict(BIG, wage=1200, fee=240, price=120); usd = dict(BIG, wage=20, fee=4, price=2, fee_step=0.2)       # 比が同じ
    late = dict(H=150, rate_kg_h=170, people=4, crew="all", due_h=40)
    a, b, c, d = page("[tool.evaluate(x) for x in q]", [yen, usd, dict(yen, **late), dict(usd, **late)])
    for x, y in ((a, b), (c, d)):
        assert x["best"]["design"] == y["best"]["design"] and x["designs"] == y["designs"]
        assert {k: m["design"] for k, m in x["means"].items()} == {k: m["design"] for k, m in y["means"].items()}
        assert abs(x["best"]["cost"] / y["best"]["cost"] - 60) < 1e-6 and abs(x["best"]["hours"] - y["best"]["hours"]) < 1e-9
    assert abs(a["limit"]["fee"] / b["limit"]["fee"] - 60) < 1e-6 and abs(c["short"]["fee"] / d["short"]["fee"] - 60) < 1e-6
    assert len(b["curve"]) == 101 and abs(b["curve"][-1][0] - 20) < 1e-9


def test_the_collection_point_and_the_means_are_kept():
    kinds = ["self", "handcart", "mech"]
    free, corner, move, few = page("[tool.evaluate(x) for x in q]", [BIG, dict(BIG, depot="corner"), dict(BIG, depot="move"), dict(BIG, kinds=kinds)])
    assert {m["depot"] for m in corner["means"].values()} == {"corner"} and {m["depot"] for m in move["means"].values()} == {"move"}
    assert set(few["means"]) <= set(kinds) and few["means"] == {k: m for k, m in free["means"].items() if k in kinds}
    for k, m in free["means"].items():                                               # 安い方を選ぶ ＝ 2 つを別々に計算した時の安い方
        assert m["cost"] == min(x["means"][k]["cost"] for x in (corner, move) if k in x["means"])
    assert page("tool.evaluate(q)", dict(H=50, depot="move")) == {"outside": {"depot": [1.0, None]}}
    assert page("tool.evaluate(q)", dict(kinds=[])) == {"outside": {"kinds": [1, 7]}}


def test_one_side_left_out_gives_no_fee_limit():
    robots, none, remote = page("[tool.evaluate(x) for x in q]", [dict(BIG, kinds=k) for k in (["mech"], ["handcart"], ["remote", "mech"])])
    assert robots["best"] and not robots["stages"]["manual"]["best"] and none["best"] and not none["stages"]["automated"]["best"]
    assert [r["limit"] for r in (robots, none, remote)] == [None] * 3 and [r["short"] for r in (robots, none, remote)] == [None] * 3
    need = page("[tool.crew_needed(x) for x in q]", [dict(BIG, kinds=k) for k in (["mech"], ["self", "hand"], list(tool.KINDS))])
    assert [(n["manual_by"], n["automated_by"]) for n in need] == [(None, "mech"), ("self", "hand"), ("handcart", "mech")]


def test_constants_are_the_ones_of_the_experiments():
    import pick6
    assert tool.KINDS == pick6.KINDS and tool.MOVE_FROM_HA * 1e4 == A.MOVE_FROM_M2


def test_a_required_saving_lowers_the_fee_limit():
    q = dict(BIG, kinds=list(tool.KINDS)); r0, same, r5, r40 = page("[tool.evaluate(x) for x in q]", [q, dict(q, saving=0), dict(q, saving=5), dict(q, saving=40)])
    assert r0 == same and {k: x for k, x in r0.items() if k != "limit"} == {k: x for k, x in r5.items() if k != "limit"}      # 上限のほかは変わらない
    m, x = r5["limit"]["without"], r5["limit"]["robot"]
    assert m == r0["limit"]["without"] and abs(r5["limit"]["fee"] - (0.95 * m["cost"] - x["labour"]) / x["machine_h"]) < 1e-6
    assert r0["limit"]["fee"] > r5["limit"]["fee"] > 0 > r40["limit"]["fee"]
    at = page("tool.evaluate(q)", dict(q, fee=r5["limit"]["fee"]))["stages"]["automated"]["best"]["cost"]                     # その料金で、ロボットの最安がちょうど 5% 安い
    assert abs(at / m["cost"] - 0.95) < 1e-9
    assert page("tool.evaluate(q)", dict(saving=60)) == {"outside": {"saving": [0, 50]}}
