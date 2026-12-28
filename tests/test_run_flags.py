"""run_expNN 共通フラグ parser の契約（設計04 §3.8）＝exp 非依存の共有インフラ。

run_exp006 のオーケストレーション検証（run_u_tree の viz 順序/defer・--regen summary の sim 0）は
exp006 固有なので tests/test_exp006_run_flags.py に分離した（この parser 契約だけが共有）。
"""
from __future__ import annotations

import pytest

from src.experiment.runner import run_arg_parser


def test_parser_flags_and_exclusivity():
    """共通 parser: 各フラグが読める・--viz-only/--regen/--defer-viz は排他（同時指定は usage エラー）。"""
    ap = run_arg_parser()
    a = ap.parse_args(["--regen", "summary", "--u", "0.15"])
    assert a.regen == "summary" and a.u == 0.15 and not a.viz_only and not a.defer_viz
    assert ap.parse_args(["--speed", "1.0"]).speed == 1.0          # 速度掃引の差分実行（設計 exp007/04 §B.5）
    assert ap.parse_args([]).speed is None                         # 省略時は全速度水準
    assert ap.parse_args(["--defer-viz"]).defer_viz is True
    assert ap.parse_args(["--viz-only", "--rm-traces"]).rm_traces is True
    with pytest.raises(SystemExit):
        ap.parse_args(["--viz-only", "--regen", "summary"])        # 排他グループ
