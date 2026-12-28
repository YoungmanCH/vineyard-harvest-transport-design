"""給仕公平指標（doc28）の契約テスト。

active_eff_gap / burden_pc / crates_gap が「割当量(畝/箱)に不変で、給仕(待ち+自己運搬)の不公平を測る」
という題意を満たすことを、PickerStat を直接組んで検証する（純関数＝World 非依存）。fixture は
Σphase_s == makespan（時間収支の保存則・state.py:39）を満たすよう作る。
"""
import pytest

from src.sim_rt.metrics import PickerStat, fairness_aggregates, _cv
from src.sim_rt.state import P


def _pstat(pid: int, *, harvest: float, wait: float = 0.0, carry: float = 0.0,
           idle: float = 0.0, crates: int, makespan: float) -> PickerStat:
    """相→時間を与えて PickerStat を作る。Σphase_s == makespan を呼び出し側で保つこと。"""
    phase = {P.PICKING: harvest, P.WAITING: wait, P.SELF_TO_DEPOT: carry, P.DONE: idle}
    return PickerStat(pid=pid, phase_s=phase, waits=(), travel_m=0.0,
                      crates=crates, carried_kg=0.0, makespan_s=makespan)


def test_active_eff_excludes_idle():
    """遊休が大きくても active_eff は高い＝早終わり(割当量)に不変。"""
    p = _pstat(0, harvest=900, wait=100, idle=1000, crates=10, makespan=2000)
    assert p.eff == pytest.approx(900 / 2000)          # 遊休込み＝低い
    assert p.active_eff == pytest.approx(900 / 1000)   # 遊休除外＝高い


def test_burden_pc_guards_zero_crates():
    assert _pstat(0, harvest=0.0, crates=0, makespan=10.0).burden_pc == 0.0


def test_burden_pc_counts_wait_and_self_carry():
    """給仕負担＝(ロボ待ち＋自己運搬)/箱。"""
    p = _pstat(0, harvest=600, wait=120, carry=80, idle=0, crates=5, makespan=800)
    assert p.burden_pc == pytest.approx((120 + 80) / 5)


def test_gap_invariant_to_assignment_size():
    """条件1：仕事量が違う(端数)が給仕は同質(働き時間に比例) → active_eff_gap≈0・crates_gap>0。"""
    heavy = _pstat(0, harvest=700, wait=70, crates=10, idle=0,   makespan=770)  # Σ=770
    light = _pstat(1, harvest=350, wait=35, crates=5,  idle=385, makespan=770)  # Σ=770
    fa = fairness_aggregates([heavy, light])
    assert fa.active_eff_gap < 0.02     # 給仕同質→ほぼ0（旧 eff_gap は大きく出る）
    assert fa.crates_gap > 0            # 割当偏りは別軸でちゃんと出る


def test_gap_surfaces_real_service_unfairness():
    """条件2：仕事量同じで待ちが違う → active_eff_gap/burden_pc が顕在化。"""
    near = _pstat(0, harvest=800, wait=50,  idle=150, crates=10, makespan=1000)  # Σ=1000
    far  = _pstat(1, harvest=800, wait=200, idle=0,   crates=10, makespan=1000)  # Σ=1000
    fa = fairness_aggregates([near, far])
    assert fa.active_eff_gap > 0.1
    assert fa.burden_pc_gap == pytest.approx((200 - 50) / 10)   # =15 s/crate
    assert fa.burden_pc_worst == pytest.approx(200 / 10)
    assert fa.crates_gap == pytest.approx(0.0)                  # 仕事量は同じ＝割当偏りなし


def test_equal_pickers_zero_gap_and_cv():
    same = [_pstat(i, harvest=900, wait=100, idle=0, crates=10, makespan=1000) for i in range(3)]
    fa = fairness_aggregates(same)
    assert fa.active_eff_gap == 0.0 and fa.crates_gap == 0.0
    assert fa.active_eff_cv == 0.0
    assert _cv([s.active_eff for s in same]) == 0.0


def test_empty_pickers_safe():
    fa = fairness_aggregates([])
    assert fa.active_eff_gap == 0.0 and fa.crates_gap == 0.0 and fa.burden_pc_worst == 0.0
