"""decide の覚えの名前（slot）が、ファイルをまたいで重ならない事（一覧 75。書き手 daily-command-list-71）。

r5_early で、early.py の新しい slot を "way" にしたら、route.py の SLOT = "way"（道の選び）と同じ名前になり、
early の forget が道の選びの覚えを消していた。ここでは src/sim_rt の全部の .py を読み（動かさない）、decide の
decide・commit・release・forget・rekey・current・committed に渡す slot（3 つ目の引数）を集める:
- 文字の値で渡す所（"spot" など）は、その値のまま。
- 名前で渡す所（SPOT など）は、そのファイルの頭の `名前 = "値"` か、from … import で持って来た元のファイルの物。
- 名前が引けない slot（式・引数で渡す物）は、decide.py の中の、slot を引数で受ける所だけを許す。
期待: 1 つの値を決める頭の名前は 1 つだけ（ファイル・名前の組が 2 つ以上なら重なり）。文字の値で渡す所の値も、
どこかの頭の名前で決めてある値（決めた所が 1 つ）。見張りが効く事は、"way" を 2 つのファイルで決めた
小さい写しで、重なりが出る事で見る。
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "sim_rt"
FUNCS = {"decide", "commit", "release", "forget", "rekey", "current", "committed"}


def _consts(tree: ast.Module) -> dict[str, str]:
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            out[node.targets[0].id] = node.value.value
    return out


def _imports(tree: ast.Module) -> dict[str, tuple[str, str]]:
    """from .x import A as B → {B: (x, A)}（同じ包みの中の、相対の import だけ）。"""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level >= 1 and node.module:
            for a in node.names:
                out[a.asname or a.name] = (node.module.split(".")[-1], a.name)
    return out


def slot_clash(sources: dict[str, str]) -> tuple[dict[str, set[tuple[str, str]]], list[str], list[str]]:
    """sources = {ファイルの名前（拡張子なし）: 中身}。返す物: (値 → それを slot として決めた (ファイル, 名前) の組,
    引けなかった slot の所, 決めた名前の無い文字の値の所)。"""
    trees = {m: ast.parse(s) for m, s in sources.items()}
    consts = {m: _consts(t) for m, t in trees.items()}
    used: dict[str, set[tuple[str, str]]] = {}
    loose: list[str] = []
    literal: list[tuple[str, str]] = []
    for m, t in trees.items():
        imp = _imports(t)
        for node in ast.walk(t):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            via = isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "decide"
            bare = m == "decide" and isinstance(f, ast.Name)
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
            if not (via or bare) or name not in FUNCS:
                continue
            arg = node.args[2] if len(node.args) > 2 else next((k.value for k in node.keywords if k.arg == "slot"), None)
            if arg is None:
                continue                                   # forget(tr, rid): その台の全部
            where = f"{m}.py:{node.lineno}"
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                literal.append((arg.value, where))
            elif isinstance(arg, ast.Name) and arg.id in consts[m]:
                used.setdefault(consts[m][arg.id], set()).add((m, arg.id))
            elif isinstance(arg, ast.Name) and arg.id in imp and imp[arg.id][0] in consts \
                    and imp[arg.id][1] in consts[imp[arg.id][0]]:
                src, nm = imp[arg.id]
                used.setdefault(consts[src][nm], set()).add((src, nm))
            elif isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) and arg.value.id in consts \
                    and arg.attr in consts[arg.value.id]:
                used.setdefault(consts[arg.value.id][arg.attr], set()).add((arg.value.id, arg.attr))
            elif not (m == "decide" and isinstance(arg, ast.Name) and arg.id == "slot"):
                loose.append(where)
    orphan = [f"{where} {v!r}" for v, where in literal if v not in used]
    return used, loose, orphan


def _tree() -> dict[str, str]:
    out = {}
    for p in sorted(ROOT.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        assert p.stem not in out or p.stem == "__init__", f"同じ名前のファイル {p.stem}"
        out[p.stem] = p.read_text(encoding="utf-8")
    return out


def test_slot_names_do_not_clash_across_files() -> None:
    used, loose, orphan = slot_clash(_tree())
    clash = {v: sorted(ws) for v, ws in used.items() if len(ws) > 1}
    assert clash == {}, f"slot の名前が重なる: {clash}"
    assert loose == [], f"名前の引けない slot: {loose}"
    assert orphan == [], f"決めた名前の無い文字の slot: {orphan}"
    assert {"way", "spot", "out_way"} <= set(used)          # 見ている所が空でない（route と early の slot が入る）


def test_the_check_finds_the_r5_clash() -> None:
    """r5_early の形: early.py に WAY = "way"、route.py に SLOT = "way"。どちらも decide に渡す。"""
    route = 'from . import decide\nSLOT = "way"\ndef f(tr, rid):\n    decide.forget(tr, rid, SLOT)\n'
    early = 'from . import decide\nWAY = "way"\ndef g(tr, rid):\n    decide.commit(tr, rid, WAY, 1)\n'
    used, loose, orphan = slot_clash({"route": route, "early": early})
    assert used == {"way": {("route", "SLOT"), ("early", "WAY")}} and loose == [] and orphan == []
    early_ok = early.replace('"way"', '"out_way"')
    used, _, _ = slot_clash({"route": route, "early": early_ok})
    assert all(len(ws) == 1 for ws in used.values())
