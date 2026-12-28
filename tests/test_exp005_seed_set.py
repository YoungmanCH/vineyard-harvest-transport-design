"""設計書 04 T6: seed_set(seed, n_reps) は [seed .. seed+n_reps-1]（yaml 基点から母集団の唯一の定義）。"""
from src.config.schema import seed_set


def test_seed_set_range():
    assert seed_set(0, 1) == [0]
    assert seed_set(0, 3) == [0, 1, 2]
    assert seed_set(7, 2) == [7, 8]


def test_seed_set_head_is_representative():
    # 図・gif は先頭 seed を描く。先頭は基点そのもの。
    assert seed_set(5, 4)[0] == 5
