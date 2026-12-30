"""web/simulate.py（ブラウザで動くシミュレーション）が、元の run_final_a.run_one と同じ値を返す事と、斜めの畑・集荷場・通れない所が、決めたとおりに動く事。"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "model"), str(ROOT / "web")) if p not in sys.path]
import run_final_a as A
import simulate as S

SMALL = dict(W=40.0, H=25.0, people=3)


@pytest.mark.parametrize("way,load", (("handcart", 4), ("mech", 2)))
@pytest.mark.parametrize("wrap", (False, True))
def test_rectangle_is_the_original_simulation(way, load, wrap):
    r = S.run(dict(SMALL, way=way, load=load, training="vsp", spacing=2.5), force_wrap=wrap)
    one = A.run_one(0, r["farm"], r["design"], A.Var("web", kappa=load))
    assert r["ok"] and one["ok"] == 1 and {k: repr(one[k]) for k in r["m"]} == {k: repr(v) for k, v in r["m"].items()}


def test_slanted_edge_is_walked_between_the_two_rows():
    from src.domain import geometry as G
    q = dict(S.DEFAULT, W=40.0, H=20.0, H_right=60.0)
    lanes = G.LanePitch(4.0, "row")
    with S.slanted(q, True):                          # 端は x = 2 で 22 m、x = 6 で 26 m: (26 − 20) + (26 − 25) + 4
        assert G.field_distance((2.0, 20.0), (6.0, 25.0), 0.0, lanes) == pytest.approx(11.0)
        assert G.field_path((2.0, 20.0), (6.0, 25.0), 0.0, lanes) == ((2.0, 20.0), (2.0, 26.0), (6.0, 26.0), (6.0, 25.0))
    assert G.field_distance((2.0, 20.0), (6.0, 25.0), 25.0, lanes) == pytest.approx(9.0)      # 包みを外した後は、元のまま


def test_everything_is_delivered_to_the_chosen_place():
    q = dict(SMALL, H_right=40.0, way="mech", training="overhead_nocross", depot={"x": 40.0, "side": "far"}, start={"x": 20.0, "side": "near"}, block_kind="robot", blocks=[{"x": 10.0, "y": 12.0}])
    first, high = {}, [0.0]
    def watch(w, t):
        first.setdefault("people", [p.pos for p in w.pickers]); first.setdefault("robot", w.robots[0].pos)
        high[0] = max(high[0], *(p.pos[1] for p in (*w.pickers, *w.robots)))
    r = S.run(q, watch=watch)
    assert r["ok"] and r["world"].field.depot == first["robot"] == (38.0, S.edge(r["q"], 38.0)) and first["people"] == [(18.0, 0.0)] * 3
    assert high[0] <= 40.0 and abs(r["m"]["delivered_kg"] - r["total"]) < 1e-6


@pytest.mark.parametrize("q,why", ((dict(way="handcart", blocks=[{"x": 10.0, "y": 12.0}]), "handcart_blocks"), (dict(way="mech", blocks=[{"x": 10.0, "y": 0.1}]), "block_edge"),
                                   (dict(way="mech", training="vsp", spacing=2.5, block_kind="both", blocks=[{"x": 10.0, "y": 8.0}, {"x": 10.0, "y": 16.0}]), "block_two"),
                                   (dict(way="mech", move=True, H_right=40.0), "move")))
def test_combinations_that_cannot_be_simulated_are_refused(q, why):
    assert S.answer(dict(SMALL, **q)) == {"refused": why}


def test_list_of_files_is_enough():
    """web/sim_files.json のファイルだけで動く（ブラウザは、この一覧の物だけを読む）。"""
    files = json.loads((ROOT / "web" / "sim_files.json").read_text())["files"]
    code = f"""
import sys
root, files = {str(ROOT)!r} + "/", set({files!r})
def hook(e, a):
    if e == "open" and isinstance(a[0], str) and a[0].startswith(root) and "__pycache__" not in a[0] and "/." not in a[0][len(root) - 1:] and a[0][len(root):] not in files: print("MISSING", a[0][len(root):])
sys.path[:0] = [root + "web", root + "model", root]; sys.addaudithook(hook)
import simulate as S, run_final_a as A
for way in ("handcart", "self1", "mech", "hand", "follow_f2"):
    for tr in S.BASE_YIELD:
        for c in ("kg10", "kg20"): S.setup(dict(way=way, training=tr, crate=c)); A.physics(way, c, 3.5, A.Var("web"))
"""
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True, cwd="/").stdout
    assert "MISSING" not in out and all((ROOT / f).is_file() for f in files)
