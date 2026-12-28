"""cea21: 通れない所の置き方（計画 §2.1 (c)）。"""
import pytest

from src.domain import blocks


@pytest.mark.parametrize("one", [True, False])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_counts_are_nested_and_repeatable(one, seed):
    two, five, ten = (blocks.place(n, 40, 100.0, seed, one_per_lane=one) for n in (2, 5, 10))
    assert ten[:5] == five and five[:2] == two
    assert ten == blocks.place(10, 40, 100.0, seed, one_per_lane=one)
    assert all(0 <= k <= 40 and 0.0 < y < 100.0 for k, y in ten)
    if one:
        assert len({k for k, _y in ten}) == 10


def test_one_free_lane_is_kept_and_counts():
    pts = blocks.place(3, 3, 100.0, 1, one_per_lane=True)
    assert len({k for k, _y in pts}) == 3
    many = blocks.place(3, 3, 100.0, 1, one_per_lane=False)
    assert len({k for k, _y in many}) <= 3
    with pytest.raises(ValueError):
        blocks.place(4, 3, 100.0, 1, one_per_lane=True)
    assert blocks.count(5, 100.0, 100.0) == 5 and blocks.count(2, 60.0, 40.0) == 0
