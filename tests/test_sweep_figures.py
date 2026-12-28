"""figures の掃引集計ロジック（_agg）の特性テスト。

帯は IQR（q25/q75）を最近接順位で取る。リファクタ（定数命名・percentile 関数化）の前後で
中央値線・帯・生点が変わらないことを固定する。
"""
from src.analysis.figures import _agg


def test_agg_returns_median_iqr_and_points():
    """[0.1..0.5] の u=0.3 群で median=0.3・IQR=(0.2,0.4)、単点 u=0 はすべて 0.9。"""
    rows = [{"cond": "C1", "training": "overhead", "method": "fifo", "u": 0.3, "Eff": v}
            for v in [0.1, 0.2, 0.3, 0.4, 0.5]]
    rows += [{"cond": "C1", "training": "overhead", "method": "fifo", "u": 0.0, "Eff": 0.9}]
    # 別 (cond,method) は無視されること
    rows += [{"cond": "C2", "training": "overhead", "method": "fifo", "u": 0.3, "Eff": 99.0}]
    # 別仕立て（vsp）も無視されること＝混在集計しない
    rows += [{"cond": "C1", "training": "vsp", "method": "fifo", "u": 0.3, "Eff": 99.0}]

    us, med, lo, hi, pts = _agg(rows, "C1", "fifo", "Eff", "overhead")

    assert us == [0.0, 0.3]
    assert med == [0.9, 0.3]                  # median([0.9]), median(0.1..0.5)
    assert lo == [0.9, 0.2]                   # 最近接順位 p=0.25 → idx 1 → 0.2
    assert hi == [0.9, 0.4]                   # 最近接順位 p=0.75 → idx 3 → 0.4
    assert (0.3, 0.3) in pts and (0.0, 0.9) in pts and len(pts) == 6
