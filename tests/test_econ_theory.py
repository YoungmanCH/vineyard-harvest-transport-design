"""doc04 §6: 経済性の純関数（theory.py 追記分）のユニット。sim・fixture 不要（スカラ引数）。

アンカーは C2 幾何・v=0.5（d̄=100 m → T_cycle=420 s・μ_R=8.571 箱/h・t_go=200 s・t_ex=10 s・
p̂=3.5・N=5）＝doc04 §1.2/§1.3 ④の数値例のピン留め。
"""
import pytest

from src.domain import theory

N, P_HAT = 5, 3.5
MU_R = 3600.0 / 420.0          # C2 幾何・v=0.5（T_cycle = 2·100/0.5 + 10 + 10）
T_GO, T_EX = 200.0, 10.0


def test_tau_np_degenerates():                     # T1: s=0/1 の縮退と cap クランプ（§1.3 ②）
    base = theory.mmrn(N, 3, P_HAT, MU_R)["Wq_s"] + T_GO + T_EX
    assert theory.tau_np_s(N, 3, P_HAT, MU_R, w_extra_s=T_GO, t_ex_s=T_EX) == pytest.approx(base)
    assert theory.tau_np_s(N, 3, P_HAT, MU_R, s=1.0, t_carry=333.0) == pytest.approx(333.0)
    assert theory.tau_np_s(N, 3, P_HAT, MU_R, w_extra_s=T_GO, t_ex_s=T_EX,
                           cap_robot_s=50.0) == pytest.approx(50.0)


def test_l_np_little_identity():                   # T2: L_np = λ_eff·τ_np/3600（Little 恒等）
    m = theory.mmrn(N, 3, P_HAT, MU_R)
    tau = theory.tau_np_s(N, 3, P_HAT, MU_R, w_extra_s=T_GO, t_ex_s=T_EX)
    assert theory.l_np(N, 3, P_HAT, MU_R, w_extra_s=T_GO,
                       t_ex_s=T_EX) == pytest.approx(m["lam_eff"] * tau / 3600.0)


def test_l_np_is_boundary_corrected():             # T3: 生 L と別物（C2: 0.76 vs 1.48・§1.3 ④＝v1 の誤りの番人）
    assert theory.l_np(N, 3, P_HAT, MU_R, w_extra_s=T_GO, t_ex_s=T_EX) == pytest.approx(0.761, abs=0.01)
    assert theory.mmrn(N, 3, P_HAT, MU_R)["L"] == pytest.approx(1.48, abs=0.01)   # ＝課金に使わない側


def test_c_total_anchor_and_argmin():              # T4: §1.3 ④（C=6.39/4.43/4.83 → R*=2）
    ct = [theory.c_total(N, R, P_HAT, MU_R, 1.0, 2.4, w_extra_s=T_GO, t_ex_s=T_EX) for R in (1, 2, 3)]
    assert ct == pytest.approx([6.39, 4.43, 4.83], abs=0.01)
    assert theory.r_star_econ(N, P_HAT, MU_R, 1.0, 2.4, 8, w_extra_s=T_GO, t_ex_s=T_EX) == 2


def test_delta_c_sign_rule():                      # T5: ΔC(2)>0（2 台目は得）・ΔC(3)≤0（打ち切り・§1.3）
    d2 = theory.delta_c(N, 2, P_HAT, MU_R, 1.0, 2.4, w_extra_s=T_GO, t_ex_s=T_EX)
    d3 = theory.delta_c(N, 3, P_HAT, MU_R, 1.0, 2.4, w_extra_s=T_GO, t_ex_s=T_EX)
    assert d2 == pytest.approx(1.95, abs=0.01) and d2 > 0.0 >= d3


def test_delta_c_telescopes():                     # T6: ΣΔC = C(1)−C(r_max)（定義の整合）
    tot = sum(theory.delta_c(N, R, P_HAT, MU_R, 1.0, 2.4, w_extra_s=T_GO, t_ex_s=T_EX)
              for R in range(2, 7))
    c1 = theory.c_total(N, 1, P_HAT, MU_R, 1.0, 2.4, w_extra_s=T_GO, t_ex_s=T_EX)
    c6 = theory.c_total(N, 6, P_HAT, MU_R, 1.0, 2.4, w_extra_s=T_GO, t_ex_s=T_EX)
    assert tot == pytest.approx(c1 - c6, rel=1e-9)


def test_r_star_econ_boundaries():                 # T7: c_w→0 → 1 台／c_R→0 → 行列消滅点（⚠ r_max ではない）
    assert theory.r_star_econ(N, P_HAT, MU_R, 1.0, 1e-9, 8) == 1
    r0 = theory.r_star_econ(N, P_HAT, MU_R, 1e-9, 1.0, 8)
    assert theory.mmrn(N, r0, P_HAT, MU_R)["Wq_s"] < 1.0    # 行列成分が消える台数まで増車（R≥N で平坦）


def test_r_star_econ_ratio_only():                 # T8: (c_R,c_w) 同倍で R* 不変（比のみ依存・§1.3 ③）
    a = theory.r_star_econ(N, P_HAT, MU_R, 1.0, 2.4, 8, w_extra_s=T_GO, t_ex_s=T_EX)
    b = theory.r_star_econ(N, P_HAT, MU_R, 10.0, 24.0, 8, w_extra_s=T_GO, t_ex_s=T_EX)
    assert a == b


def test_r_star_econ_monotone_in_cr():             # T9: c_R↑ → R*_econ 広義単調減少
    rs = [theory.r_star_econ(N, P_HAT, MU_R, cr, 1.0, 8, w_extra_s=T_GO, t_ex_s=T_EX)
          for cr in (0.05, 0.2, 1.0, 5.0)]
    assert all(rs[i] >= rs[i + 1] for i in range(len(rs) - 1))


def test_gate_lowers_r_star_econ():                # T10: 自己運搬の代替で gate は低 R に底（P4-3 の解析側）
    s_by_r = {1: 0.5, 2: 0.3, 3: 0.05}             # R↓ で s↑（scis 実測 6/41/54% の形・§1.4）
    gate = theory.r_star_econ(N, P_HAT, MU_R, 1.0, 2.4, 8, w_extra_s=T_GO, t_ex_s=T_EX,
                              s_by_r=s_by_r, t_carry=300.0, cap_robot_s=300.0 + T_EX)
    plain = theory.r_star_econ(N, P_HAT, MU_R, 1.0, 2.4, 8, w_extra_s=T_GO, t_ex_s=T_EX)
    assert gate <= plain


def test_r_star_w_anchors():                       # T11: §1.2 ④（None セル込み）のピン留め
    assert theory.r_star_w(N, P_HAT, MU_R, 30.0, 8) == 3                       # 予測型（w_extra=0）
    assert theory.r_star_w(N, P_HAT, MU_R, 120.0, 8) == 2
    assert theory.r_star_w(N, P_HAT, MU_R, 120.0, 8, w_extra_s=T_GO) is None   # 反応型＝台数で不可
    assert theory.r_star_w(N, P_HAT, MU_R, 300.0, 8, w_extra_s=T_GO) == 3


def test_eff_predicted_anchors():                  # T12: 解析 Eff が論文 Table II C2 を約 1% で再現（§1.2 ④）
    react = theory.eff_predicted(N, 3, P_HAT, MU_R, w_extra_s=T_GO, t_ex_s=T_EX)
    pred = theory.eff_predicted(N, 3, P_HAT, MU_R, t_ex_s=T_EX)
    assert react == pytest.approx(0.822, abs=0.005)        # 実測 0.833（FIFO・論文 Table II）
    assert pred == pytest.approx(0.979, abs=0.005)         # 実測 0.984（predictive）
    effs = [theory.eff_predicted(N, R, P_HAT, MU_R, t_ex_s=T_EX) for R in (1, 2, 3, 4)]
    assert all(effs[i] < effs[i + 1] for i in range(3))    # R↑ で単調改善


def test_r_star_eff_anchor_and_ceiling():          # T13: Eff 目標の必要台数と方式の天井（§1.2 ④）
    assert theory.r_star_eff(N, P_HAT, MU_R, 0.95, 8, t_ex_s=T_EX) == 3        # 予測型（R=2:0.899・R=3:0.979＝両側に余裕）
    assert theory.r_star_eff(N, P_HAT, MU_R, 0.85, 8, w_extra_s=T_GO,
                             t_ex_s=T_EX) is None          # 反応型の天井 0.830 ＝台数で不可
    # ⚠ 0.90 は予測型 R=2 の 0.8993 と 7e-4 差の際どい境界（§1.2 ④）＝閾値ピンには使わない
    #   （物理定数を 1% 動かすと割れる。運用の梯子 econ.eff_min に 0.90 を置くのは可＝テストの規律の話）


def test_r_floor_boundaries():                     # T14: §1.4 ④・全超過/空で None
    assert theory.r_floor({2: 0.41, 3: 0.06}, 0.3) == 3
    assert theory.r_floor({1: 0.9, 2: 0.5}, 0.3) is None
    assert theory.r_floor({}, 0.3) is None
