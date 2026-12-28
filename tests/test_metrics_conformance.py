"""metrics.Metrics が report.yaml の指標宣言に準拠することを保証する契約テスト。

「指標の集合は report.yaml が単一ソース／各指標の計算式は metrics が単一ソース」を結ぶ。report.yaml の
measured 指標の source（既定=key）は Metrics の属性として解決できなければならない（report.summary_row
が `getattr(metrics, source)` で引くため）。design 指標は設計値（record.design 由来）なので除外する。
"""
from dataclasses import fields

from src.analysis.report import load_report_spec
from src.analysis.metrics import Metrics


def test_metrics_surface_conforms_to_report_yaml():
    """report.yaml の全 measured source が Metrics のフィールドに存在する（未知指標を参照しない）。"""
    names = {f.name for f in fields(Metrics)}
    missing = [
        (m.key, m.source or m.key)
        for m in load_report_spec().metrics
        if not (m.source or m.key).startswith("design.") and (m.source or m.key) not in names
    ]
    assert not missing, f"report.yaml が Metrics に無い指標を参照: {missing}"
