"""Condition / theory: 設計負荷 ρ が定常域に収まるか（解析量は theory 経由）。"""
from tests._world import CONDITIONS, SPEC
from src.domain import theory


def test_rho_is_stationary():
    """0 < ρ < 1（M/M/c の定常性）。"""
    for name, c in CONDITIONS.items():
        assert 0 < theory.rho(c, SPEC) < 1, f"{name}: rho={theory.rho(c, SPEC)}"


def test_rho_in_design_band():
    """設計帯 0.6〜0.85（方式差が出る負荷域）に収まる。"""
    for name, c in CONDITIONS.items():
        assert 0.6 <= theory.rho(c, SPEC) <= 0.85, f"{name}: rho={theory.rho(c, SPEC):.3f} が設計帯外"
