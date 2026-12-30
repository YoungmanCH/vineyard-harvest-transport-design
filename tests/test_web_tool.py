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
