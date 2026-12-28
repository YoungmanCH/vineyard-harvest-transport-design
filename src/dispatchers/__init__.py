"""配車方式レジストリ。方式名（各実験 config の methods）→ Dispatcher を解決する。"""
from __future__ import annotations

from .round_robin import RoundRobin
from .fifo import Fifo
from .nearest_neighbor import NearestNeighbor
from .predictive import Predictive, PredictiveAdaptive, PredictiveOracle
from .wait_aware import WaitAware
from .wait_aware_reject import WaitAwareReject
from .self_transport import SelfTransport

_REGISTRY = {
    cls.name: cls
    for cls in (RoundRobin, Fifo, NearestNeighbor, Predictive, WaitAware,
                PredictiveAdaptive, PredictiveOracle, WaitAwareReject, SelfTransport)
}


def get_dispatcher(name: str):
    """方式名から Dispatcher インスタンスを生成する。"""
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise ValueError(f"unknown method: {name!r} (available: {list(_REGISTRY)})")


def available_methods() -> list[str]:
    """登録済みの全方式名（CLI の choices などに使う）。"""
    return list(_REGISTRY)
