"""geometry: 距離(Manhattan)・畝株数の純関数を検証（分割は layout.partition_rows＝test_layout）。"""
from src.domain.geometry import (
    distance, dist_from_depot, avg_dist_from_depot, vines_per_row,
)
from src.domain.models.field import Field


def test_distance_is_manhattan():
    assert distance((0, 0), (3, 4)) == 7


def test_dist_from_depot_default_corner():
    assert dist_from_depot(Field(W=10, H=20), (3, 4)) == 7   # depot=(0,0)


def test_avg_dist_from_depot_is_half_perimeter_components():
    assert avg_dist_from_depot(Field(W=10, H=20)) == 15       # 10/2 + 20/2


def test_vines_per_row_floor():
    """1畝の株数は floor（半端な間隔には植えられない＝はみ出し禁止）。収量・箱数の元になる単一定義。"""
    assert vines_per_row(20.0, 3.0) == 6     # ⌊20/3⌋=6（6×3=18m。7株なら21m で畝外）
    assert vines_per_row(200.0, 3.0) == 66   # C3 の畝（⌊200/3⌋=66。round=67 ははみ出す）
    assert vines_per_row(60.0, 3.0) == 20    # C1（60/3=20 ちょうど）
