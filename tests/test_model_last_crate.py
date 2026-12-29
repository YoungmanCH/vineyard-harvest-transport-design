"""完了時間 T が、最後の箱（c = 1）の到着の時刻を含む事。箱を畝に置く手順では、すべての箱が満ちる時刻 T_h より早く、運搬が終わる事は無い。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import numpy as np, pandas as pd, pytest
import machine as K, model as M

BASE = dict(W=80., H=65., training="overhead", spacing=3.3, yield_x=.9, rate=2.8, way="mech", crate="kg10", N=2, R=1, depot="corner", kappa=2, speed=.5, mech_s=20., walk=0., body="", u=.1)


def run(**kw):
    g = M.geo(pd.DataFrame([{**BASE, **kw}])); o = M.model(g, parts=True); return float(o[0][0]), float(o[2][0]), g


def test_last_crate_by_hand():
    """隅の集荷拠点: 最後の箱は W + L/2 = 80 + 32.5 = 112.5 m 先。T = T_h + 2 x 112.5/0.5 + 2 x 20 = T_h + 490 s。"""
    T, Th, _ = run(); assert T == pytest.approx(Th + 490., abs=1e-6)


@pytest.mark.parametrize("way", ["mech", "follow_f2", "cart_near"])
@pytest.mark.parametrize("training", ["overhead", "vsp"])
@pytest.mark.parametrize("depot", ["corner", "move"])
@pytest.mark.parametrize("N", [1, 2, 8])
def test_transport_never_ends_before_harvest(way, training, depot, N):
    T, Th, _ = run(way=way, training=training, depot=depot, N=N, W=150., H=100.); assert T >= Th


def test_unchanged_when_transport_limits():
    """1 台が 12 人の箱を運ぶ時は運搬の能力で決まり、T は T_h よりずっと長い。最後の箱の項は効かない。"""
    T, Th, g = run(N=12, rate=8.5); assert T > 1.5 * Th
    assert T == pytest.approx(float(K.haul(g, np.array([Th]))[0][0]))
