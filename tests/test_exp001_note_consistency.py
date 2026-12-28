"""現行ノート exp001_vine.md の §4 主要表が results/exp001/data/summary.csv と一致するか検証する。

「ノート＝データ」監査。表は run_exp001（output_formats.tables / regen_vine_tables）で再生成する。
旧 exp001.md は凍結（比較用）なので対象外。生成物（results/）・リポジトリ外ノートが無い環境では skip。
"""
import csv
from pathlib import Path

import pytest

_V1 = Path(__file__).resolve().parents[1]
_SUMMARY = _V1 / "results" / "exp001" / "data" / "summary.csv"
_NOTE = _V1.parent / "logs" / "exp001_vine.md"

JP2CODE = {"巡回型": "round_robin", "FIFO": "fifo", "最近傍": "nearest_neighbor",
           "滞留考慮型": "wait_aware", "旧予測型": "predictive",
           "履歴推定予測型": "predictive_adaptive", "完全予測型": "predictive_oracle",
           "滞留考慮型+reject": "wait_aware_reject", "自己運搬": "self_transport"}
CONDS = ["C1", "C2", "C3"]

if not (_SUMMARY.exists() and _NOTE.exists()):
    pytestmark = pytest.mark.skip(reason="results/ または exp001_vine.md が無い環境ではノート整合監査を skip")


# 各論理表は仕立てごとに2ブロック（_emit の出力順＝vsp 先・overhead 後）。両ブロックを対応 training と照合する。
TRAININGS = ["vsp", "overhead"]


def _S(training):
    return {(r["cond"], r["method"]): r for r in csv.DictReader(open(_SUMMARY))
            if r["training"] == training}


def _note():
    return _NOTE.read_text(encoding="utf-8")


def _header_rows(md, header_prefix):
    """header_prefix で始まる表ヘッダ行の位置（文書順＝vsp, overhead）。"""
    return [k for k, l in enumerate(md) if l.startswith(header_prefix)]


def test_eff_matrix_matches_summary():
    """§4.1 Eff マトリクス（vsp/overhead 両ブロック）の各セル（avg/std/min）が summary.csv と一致。"""
    md = _note().splitlines()
    pos = _header_rows(md, "| 方式 \\ 条件 |")
    assert len(pos) == len(TRAININGS), f"Eff 行列は仕立てごとに2ブロックのはず（{len(pos)}）"
    for tr, i in zip(TRAININGS, pos):
        S = _S(tr)
        for line in md[i + 2:i + 2 + len(JP2CODE)]:
            cells = [c.strip().replace("*", "") for c in line.strip().strip("|").split("|")]
            code = JP2CODE[cells[0]]
            for c, cell in zip(CONDS, cells[1:]):
                avg, std, mn = [x.strip() for x in cell.split("/")]
                assert avg == f"{float(S[(c, code)]['Eff']):.3f}", f"§4.1[{tr}] {c} {cells[0]} Eff: {avg}"
                assert std == f"{float(S[(c, code)]['Eff_std']):.3f}", f"§4.1[{tr}] {c} {cells[0]} std: {std}"
                assert mn == f"{float(S[(c, code)]['Eff_min']):.3f}", f"§4.1[{tr}] {c} {cells[0]} min: {mn}"


def test_wait_table_matches_summary():
    """§4.5 待ち時間表（vsp/overhead 両ブロック・最小/平均/最大）が summary.csv と一致。"""
    md = _note().splitlines()
    pos = _header_rows(md, "| 条件 | 方式 | 最小 | 平均 | 最大 |")
    assert len(pos) == len(TRAININGS), f"待ち表は仕立てごとに2ブロックのはず（{len(pos)}）"
    checked = 0
    for tr, i in zip(TRAININGS, pos):
        S = _S(tr)
        for line in md[i + 2:]:
            if not line.lstrip().startswith("|"):
                break
            cells = [c.strip().replace(",", "").replace("*", "") for c in line.strip().strip("|").split("|")]
            cond, jp = cells[0], cells[1]
            if jp not in JP2CODE:
                continue
            code = JP2CODE[jp]
            for col, val in zip(["min_wait", "mean_wait", "max_wait"], cells[2:5]):
                assert val == f"{float(S[(cond, code)][col]):.1f}", f"§4.5待ち[{tr}] {cond} {jp} {col}: {val}"
                checked += 1
    assert checked >= 90, f"待ち表の検査セルが少ない（{checked}）"
