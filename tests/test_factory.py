"""factory: 生成の正当性と入力検証（モデルは raise しない＝検証は factory に集約）。"""
import pytest

from src.domain.factory import create_robot, create_picker


def test_create_robot_valid():
    r = create_robot(2)
    assert r.rid == 2


def test_create_robot_rejects_negative_rid():
    with pytest.raises(ValueError):
        create_robot(-1)


def test_create_picker_valid():
    p = create_picker(3, rate=3.5, v_walk=0.8)
    assert (p.pid, p.rate, p.v_walk) == (3, 3.5, 0.8)


def test_create_picker_v_walk_defaults_none():
    """v_walk 未指定は None（自己運搬不可）。"""
    assert create_picker(0, rate=3.5).v_walk is None


def test_create_picker_rejects_negative_pid():
    with pytest.raises(ValueError):
        create_picker(-1, rate=3.5)


def test_create_picker_rejects_nonpositive_rate():
    with pytest.raises(ValueError):
        create_picker(0, rate=0.0)
