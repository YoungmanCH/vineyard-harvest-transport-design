"""操作画面: 文の表（app/static/text.json）。どの言葉もそろい、片方だけの文がコードに残っていない事。"""
import ast
import json
import re
from html.parser import HTMLParser
from itertools import product

import pytest

from app import ROOT, calc, spec as S, worker
from app.text import LANGS, TABLE, TEXT, msg, say, terminal_lang
import run_final_a as A
from src.sim_rt import runner
from src.sim_rt.policy import get_policy

JA = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff01-\uff5e、。「」・〜]")
APP = ROOT / "app"
JS = re.sub(r"/\*.*?\*/", "", (APP / "static" / "app.js").read_text(encoding="utf-8"), flags=re.S)
HTML = (APP / "static" / "index.html").read_text(encoding="utf-8")


def _names(s):
    return sorted(re.findall(r"\{(\w+)\}", s))


def _python_strings():
    """app/*.py の、説明文（docstring）でない文字列。"""
    for p in sorted(APP.glob("*.py")):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
                yield p.name, n.lineno, n.value


def _used():
    """コードが使う文の番号（決まった物と、項目の表から作る物）。"""
    out = {v for _, _, v in _python_strings() if v in TEXT} | {x for x in re.findall(r'"([a-z_]+\.(?!csv"|yaml")\w+)"', JS)}
    out |= set(re.findall(r'data-t(?:-label|-title)?="([^"]+)"', HTML))
    for i in S.ITEMS:
        out |= {f"item.{i.key}", f"unit.{i.unit}", f"group.{i.group}"} | {f"choice.{i.key}.{c or 'none'}" for c in i.choices or ()}
    out |= {k for k in TEXT if k.startswith("help.") and k[5:] in S.BY_KEY}
    out |= {f"unused.{v}" for _, _, v in _python_strings() if f"unused.{v}" in TEXT}
    out |= {f"table.{c}" for c in re.findall(r'\["(\w+)", \(k\) =>', JS)}
    out |= {f"row.{c}" for c in re.findall(r'\["(\w+)", (?:m\.|ok)', JS)}
    return out


def test_every_text_has_every_language():
    assert LANGS == ("ja", "en")
    for k, row in TEXT.items():
        assert tuple(row) == LANGS, k
        if k != "unit.none":
            assert all(v.strip() for v in row.values()), k
        assert len({tuple(_names(v)) for v in row.values()}) == 1, f"値の入る所が違う: {k}"
        assert not JA.search(row["en"]), f"英語に日本語が残る: {k}"
    raw = (APP / "static" / "text.json").read_text(encoding="utf-8")
    assert len(json.loads(raw, object_pairs_hook=lambda x: x)[1][1]) == len(TEXT)          # 同じ番号が 2 回無い


def test_no_text_outside_the_table():
    """文の表の外に、日本語の文が無い（芯の誤りを見分ける形 CORE だけは別）。"""
    forms = {f for _, f in worker.CORE}
    left = [(p, n, v) for p, n, v in _python_strings() if JA.search(v) and v not in forms]
    assert not left
    assert not JA.search(JS)

    class Page(HTMLParser):
        got, here = [], None

        def handle_starttag(self, tag, attrs):
            self.here = dict(attrs).get("id")

        def handle_data(self, data):
            if data.strip():
                self.got.append((self.here, data.strip()))
    page = Page()
    page.feed(HTML)
    assert {h for h, _ in page.got} == {None, "offline"}                         # 表題と、サーバーに届かない時の 1 文（両方の言葉）だけ
    assert [d for h, d in page.got if h is None] == ["vineyard-harvest-transport-design"]


def test_codes_exist_and_are_all_used():
    used = _used()
    assert not used - set(TEXT), "表に無い番号"
    assert not set(TEXT) - used, "使っていない文"


def _codes(x):
    if isinstance(x, dict):
        if set(x) == {"code", "args"}:
            yield x
        for v in x.values():
            yield from _codes(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _codes(v)


def test_messages_from_calculation_read_in_both_languages():
    """いろいろな入力で、サーバーが返す理由が、どの言葉でも、値の抜けなしに読める。"""
    seen = set()
    for way, training, depot, body, w, n in product(S.WAYS, ("vsp", "overhead"), ("corner", "move"), ("", "w132"), (20, 300), (1, 12)):
        s = S.parse(dict(way=way, training=training, depot=depot, body=body, W=w, N=n, R=2, H=150, spacing=2.1, rate=1.0, u=0,
                         crate="kg20", due_h=5 if n == 1 else 80))
        for m in _codes(calc.evaluate(s)):
            seen.add(m["code"])
            assert set(_names(TEXT[m["code"]]["ja"])) == set(m["args"]), m
            for lang in LANGS:
                got = say(m, lang)
                assert "{" not in got and (lang == "ja" or not JA.search(got)), got
    assert {"block.many_machines", "outside.many_pickers", "note.jam", "fee.no_need", "block.wide_mech", "outside.narrow_jam"} <= seen


@pytest.mark.parametrize("bad", [dict(W=-1), dict(N=2.5), dict(N=None), dict(rate="x"), dict(way="fly"), dict(foo=1), dict(name="a" * 61), []])
def test_input_errors_in_english(bad):
    with pytest.raises(S.BadInput) as e:
        S.parse(bad)
    for m in e.value.reasons:
        assert set(_names(TEXT[m["code"]]["en"])) == set(m["args"])
        assert not JA.search(say(m, "en")) and "{" not in say(m, "en")


def test_core_reasons_are_translated():
    """この画面の範囲で、世界を組む時に芯が断る条件を広く作り、どれも訳が在る事を見る（シミュレーションは回さない）。"""
    seen = {}
    grid = product(("handcart", "cart_near", "cart_wait", "follow_f1", "follow_f2", "hand", "mech"), ("vsp", "overhead", "overhead_nocross"),
                   (1.0, 1.5, 2.0, 2.7, 4.0), ("w038", "w060", "w132", "big"), (0.5, 30.0))
    for way, training, spacing, body, rate in grid:
        s = S.parse(dict(W=20, H=20, way=way, training=training, spacing=spacing, body=body, rate=rate, N=3, R=2, walk=0.1 if rate > 1 else 0.79))
        if S.blockers(s) or S.sim_blockers(s):
            continue
        d, v = S.design(s), S.var(s)
        key = (way, training, spacing, body, rate)
        try:
            phys = A.physics(d.way, d.crate, s.rate, v)
            w = runner.build_world(A.condition(S.farm(s), d, v), phys, u=v.u, seed=0, harvest_mode="adjacent")
            p = get_policy(A.method(d, v))
            runner.check_depot_policy(w, p)
            runner.check_traffic_policy(w, p)
            runner.handcart.check(w, phys, p)
            runner.haul.check(w, phys, p)
        except (ValueError, RuntimeError) as e:
            m = worker.core_reason(e)
            seen.setdefault(m["code"], (key, str(e)))
            assert not JA.search(say(m, "en")), (key, str(e))
    assert "core.other" not in seen, seen
    assert len(seen) >= 3, seen


def test_unknown_core_reason_keeps_the_original_and_hides_paths():
    m = worker.core_reason(ValueError(f"xyz {ROOT}/a"))
    assert m["code"] == "core.other" and str(ROOT) not in say(m, "en") and "xyz" in say(m, "en")


def test_yaml_does_not_depend_on_language():
    text = S.to_yaml(S.Spec())
    assert not JA.search(text)


def test_terminal_language(monkeypatch):
    for k in ("LC_ALL", "LC_MESSAGES"):
        monkeypatch.delenv(k, raising=False)
    for value, lang in (("ja_JP.UTF-8", "ja"), ("en_US.UTF-8", "en"), ("fr_FR.UTF-8", "en"), ("C", "en")):
        monkeypatch.setenv("LANG", value)
        assert terminal_lang() == lang
    assert "8765" in say(msg("cli.port_used", port=8765), "en") and TABLE["languages"]["en"] == "English"
