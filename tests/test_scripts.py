"""ルート実行スクリプトの規約（§8.1）: import で副作用を持たない（全処理は main()/`__main__` ガード下）。

import 時に図生成・ファイル書き込みが走ると、テスト収集・再利用・並列実行で事故る（gen_exp003_figures に実害）。
module 直下は import/def/class/代入/定数・docstring・`if __name__=="__main__"` ガードのみ許す。
"""
import ast
import pathlib

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_SCRIPTS = sorted(p.name for p in _ROOT.glob("*.py"))


def _is_main_guard(node: ast.stmt) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")


def _is_type_checking_guard(node: ast.stmt) -> bool:
    """`if TYPE_CHECKING:` ブロック（型注釈専用 import・実行時 False＝副作用なし）を許す。"""
    return isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"


@pytest.mark.parametrize("script", _SCRIPTS)
def test_root_script_has_no_import_side_effects(script):
    """import で走る module 直下の副作用文（関数呼び出し・ループ等）が無いこと。"""
    allowed = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef,
               ast.ClassDef, ast.Assign, ast.AnnAssign)
    tree = ast.parse((_ROOT / script).read_text())
    offenders = []
    for n in tree.body:
        if isinstance(n, allowed) or _is_main_guard(n) or _is_type_checking_guard(n):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):   # module docstring
            continue
        offenders.append(f"L{n.lineno}:{type(n).__name__}")
    assert not offenders, f"{script}: import で走る module 直下文（main()/__main__ ガードへ移すこと）: {offenders}"
