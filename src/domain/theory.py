"""実験前に条件から導出する解析量（待ち行列・容量）。

`Condition` は純データ。解析式（T_cycle / λ / μ / ρ / FO・プロット容量）はここに集約する。
これにより「設計値（実行前に決まる量）」と「測定値（実行後にログから出る量）」を層として分ける。
physics（robot/picker/crate の値）は呼び出し側が注入する（`PhysicsParams` ポート＝domain が config に依存しない）。
"""
from __future__ import annotations

import math
from collections.abc import Mapping

from . import geometry as geom
from .ports import PhysicsParams
from .training import get_topology
from .models.harvest_plot import HarvestPlot
from .condition import Condition


def avg_dist_from_depot(cond: Condition) -> float:
    """集荷拠点からの平均片道距離 d̄ [m]（Manhattan・隅集荷で W/2 + H/2）。"""
    return geom.avg_dist_from_depot(cond.field)


def t_cycle(cond: Condition, physics: PhysicsParams) -> float:
    """1 要求あたりの往復処理時間 [s]＝ 2·(d̄/v) + 交換 + 荷下ろし。"""
    return 2 * avg_dist_from_depot(cond) / physics.robot.speed + physics.robot.exchange_time + physics.robot.unload_time


def lam(cond: Condition, physics: PhysicsParams) -> float:
    """要求発生率 λ = N · p̂ [crates/h]。"""
    return cond.N * physics.picker.harvest_rate


def mu_per_r(cond: Condition, physics: PhysicsParams) -> float:
    """ロボ 1 台あたり処理能力 μ/R = 3600 / T_cycle [crates/h]。"""
    return 3600.0 / t_cycle(cond, physics)


def rho(cond: Condition, physics: PhysicsParams) -> float:
    """利用率 ρ = λ / (R · μ/R)。"""
    return lam(cond, physics) / (cond.R * mu_per_r(cond, physics))


def t_tour(cond: Condition, physics: PhysicsParams, kappa: int) -> float:
    """1 巡回の所要時間 T_tour(κ) [s]（cea02・設計書 §1.2）＝ depot 往復 + (κ−1) ホップ + κ 交換 + 荷下ろし。

    既定（1 箱ごとの降ろす時間 0）の κ=1 は t_cycle に一致（回帰の番人）。寄り道の距離は geom.avg_hop_distance
    （棚の下を横切れる圃場は W/3 + H/3、横切れない棚と垣根は W/3 + 2H/3）。降ろす時間は sim と同じ
    unload_time + κ × unload_time_per_crate。
    """
    v = physics.robot.speed
    hop = geom.avg_hop_distance(cond.field, cross_rows=cond.training.robot_cross_rows)
    unload = physics.robot.unload_time + kappa * getattr(physics.robot, "unload_time_per_crate", 0.0)
    return (2.0 * avg_dist_from_depot(cond) / v + (kappa - 1) * hop / v
            + kappa * physics.robot.exchange_time + unload)


def mu_per_r_tour(cond: Condition, physics: PhysicsParams, kappa: int) -> float:
    """ロボ 1 台あたり処理能力 μ_R(κ) = 3600·κ / T_tour(κ) [crates/h]（cea02）。κ=1 は mu_per_r に一致。"""
    return 3600.0 * kappa / t_tour(cond, physics, kappa)


def rho_tour(cond: Condition, physics: PhysicsParams, kappa: int) -> float:
    """需要対能力比 ρ(κ) = λ / (R · μ_R(κ))（cea02）。κ=1 は rho に一致。"""
    return lam(cond, physics) / (cond.R * mu_per_r_tour(cond, physics, kappa))


def fan_out(cond: Condition, physics: PhysicsParams) -> float:
    """Fan-out FO = 1 / (p̂ · T_cycle)（p̂[/h]・T_cycle[h]）= 3600 / (p̂ · T_cycle[s])。"""
    return 3600.0 / (physics.picker.harvest_rate * t_cycle(cond, physics))


def build_plots(cond: Condition) -> list[HarvestPlot]:
    """条件から各作業者の HarvestPlot（収穫範囲＋総収量）を作る＝空間モデルの生成口。

    builder（状態構築）と theory（容量・収量・ρ 設計）が同じこの1関数を参照することで、
    分割の再構築を1か所に集約する。仕立て（cond.training.topology）の実装へ委譲する＝差し替え点。
    cond.assignments があれば明示担当範囲を使い（C3）、無ければ仕立ての自動分割（＝従来挙動・byte 一致）。
    """
    topo = get_topology(cond.training.topology)
    if cond.assignments is not None:
        if len(cond.assignments) != cond.N:
            raise ValueError(
                f"assignments の本数 {len(cond.assignments)} が N={cond.N} と不一致（1 作業者 1 assignment）")
        return topo.build_plots_from_assignments(cond, cond.assignments)
    return topo.build_plots(cond)


def crates_of(yield_kg: float, box_kg: float) -> int:
    """総収量 [kg] → 総 crate 数 = ⌈収量/box_kg⌉（最後は部分箱でも1個）。box_kg＝箱容量 [kg]。"""
    return math.ceil(yield_kg / box_kg)


def plot_capacities(cond: Condition, physics: PhysicsParams) -> list[int]:
    """各作業者（HarvestPlot）の総 crate 数（pid 順）= ⌈収量/箱容量⌉。"""
    box_kg = physics.crate.capacity
    return [crates_of(p.yield_kg, box_kg) for p in build_plots(cond)]


def plot_yields(cond: Condition) -> list[float]:
    """各作業者（HarvestPlot）の総収量 [kg]（pid 順）。位置・部分箱の計算の真値（株グリッド由来）。"""
    return [p.yield_kg for p in build_plots(cond)]


def total_crates(cond: Condition, physics: PhysicsParams) -> int:
    """圃場全体で収穫される総 crate 数（= 全方式で不変・整合性チェック用）。"""
    return sum(plot_capacities(cond, physics))


def design(cond: Condition, physics: PhysicsParams) -> dict[str, float]:
    """設計値（実行前に確定する解析量）の辞書。再現性メタ・summary 出力に使う。"""
    return {"rho": rho(cond, physics), "FO": fan_out(cond, physics), "T_cycle": t_cycle(cond, physics)}


# ---------------------------------------------------------------------------
# 有限呼源待ち行列 M/M/R//N（machine-repairman model）と ρ* の閉形式（projects/exp008/03）
# 待ち・稼働の予測（§1.3-1.4b）＋自己運搬 gate の切替閾値（§1.6）。すべて純関数・sim 非依存。
# 出典: Palm (1947)・Gross & Harris §2.8・Sztrik §3.4。農業適用: Ampatzidis et al. (2014)。
# ---------------------------------------------------------------------------

def mmrn(N: int, R: int, p_hat: float, mu_R: float) -> dict[str, float]:
    """有限呼源待ち行列 M/M/R//N（machine repairman）の定常解（doc03 §1.3/§1.4・純関数）。

    引数: N=呼源(作業者)数[人]・R=窓口(ロボ)台数[台]・p_hat=1 呼源の要求発生率[箱/h]・
          mu_R=1 窓口の処理能力=3600/T_cycle[箱/h]。
    返り値(dict): L=平均停止人数[人]・A=作業者稼働率[-]・lam_eff=実効スループット[箱/h]・
          Wq_s=平均待ちの行列成分[s](Little・max(0,·) は浮動小数クランプ §1.4)・p0=全員稼働の確率[-]。
    ⚠ Wq_s/A は実測と直接比べない（境界補正は mmrn_of が付す・§1.4b）。
    """
    r: float = p_hat / mu_R                             # 1 呼源あたり負荷比（§1.2）
    w: list[float] = [1.0] + [0.0] * N                 # p_n の非正規化重み（p_0=1 起点）
    for n in range(1, N + 1):
        c: int = math.comb(N, n)
        w[n] = (c * r ** n if n <= R
                else c * math.factorial(n) / (math.factorial(R) * R ** (n - R)) * r ** n)
    Z: float = sum(w)                                  # 正規化定数 = 1/p_0
    p: list[float] = [wi / Z for wi in w]              # 定常確率 Σp_n=1
    L: float = sum(n * p[n] for n in range(N + 1))
    lam_eff: float = p_hat * (N - L)
    Wq_h: float = max(0.0, L / lam_eff - 1.0 / mu_R)   # R≥N の -1e-16 を 0 に（§1.4）
    return {"L": L, "A": (N - L) / N, "lam_eff": lam_eff, "Wq_s": Wq_h * 3600.0, "p0": p[0]}


def mmrn_of(cond: Condition, physics: PhysicsParams) -> dict[str, float]:
    """条件版 mmrn ＋ サービス境界の補正量（§1.4b）。実測と比べるのは Wq_wait_s / A_wait。

    追加キー: t_go_s=d̄/v[s]（配車後の到達走行）・Wq_wait_s=Wq_s+t_go_s[s]（↔mean_wait_s）・
              A_wait=1−λ_eff·Wq_wait_s/(3600N)[-]（↔worker_avail・稼働時間分母）。
    ⚠ sim の待ちは到達走行を含む（scis R1・C2: 生の Wq_s=12.3 s vs 実測 203 s）＝生値を直接比べない。
    """
    m: dict[str, float] = mmrn(cond.N, cond.R, physics.picker.harvest_rate, mu_per_r(cond, physics))
    t_go: float = avg_dist_from_depot(cond) / physics.robot.speed
    w_wait: float = m["Wq_s"] + t_go
    return {**m, "t_go_s": t_go, "Wq_wait_s": w_wait,
            "A_wait": 1.0 - m["lam_eff"] * w_wait / (3600.0 * cond.N)}


def t_carry_s(cond: Condition, physics: PhysicsParams) -> float:
    """自己運搬 1 往復 [s] ＝ d̄/v_carry + d̄/v_walk + 自己荷下ろし（§1.6・物理値は PhysicsParams が単一ソース）。"""
    d: float = avg_dist_from_depot(cond)
    v_walk: float = physics.picker.walk_speed_mean
    v_carry: float = v_walk * physics.picker.carry_speed_factor
    return d / v_carry + d / v_walk + physics.picker.self_unload_time


def s_star(cond: Condition, physics: PhysicsParams, rho_load: float) -> float:
    """内生自己運搬率 s*(ρ)（§1.6 の流量バランス・純関数）。ρ≤1 で 0・較正パラメータなし。

    s* = max(0, 1−1/ρ) / (1 + R·μ_R·τ_c/N)（τ_c=T_carry/3600[h]）。gate が容量を満たす最小の
    自己運搬率を、幾何（τ_c）と負荷（ρ）だけから出す（外生 α を置かない・§1.6 ①）。
    """
    if rho_load <= 1.0:
        return 0.0
    tau_c: float = t_carry_s(cond, physics) / 3600.0
    return (1.0 - 1.0 / rho_load) / (1.0 + cond.R * mu_per_r(cond, physics) * tau_c / cond.N)


def mu_eff(cond: Condition, physics: PhysicsParams, alpha: float) -> float:
    """gate 併用時の実効容量[箱/h]（§1.6 の容量形＝doc04 の経済式が使う）＝ R·μ_R + α·N·μ_self。

    alpha=0 で R·μ_R に退化。alpha には s_star(…) か実測 s(R,π) を渡す（固定値は較正 override のみ・§3.4）。
    自己運搬 1 往復 T_carry は t_carry_s（物理値は PhysicsParams が単一ソース）。
    """
    return cond.R * mu_per_r(cond, physics) + alpha * cond.N * 3600.0 / t_carry_s(cond, physics)


def t_done(cond: Condition, physics: PhysicsParams, rho_load: float, gate: bool,
           alpha: float | None = None) -> float:
    """per-picker 完了時間の fluid 近似（§1.6 ②式・T_base=1 の相対値・純関数）。

    gate=False＝予測型: slack で 1（ハンディなし）・過負荷で容量律速 ∝ρ。
    gate=True＝react+rej: 1 箱あたり (1−s)·min(t_go+t_ex, T_carry) + s·T_carry のハンディを持ち、
    s(ρ) が容量を自動で満たすので過負荷でも飽和しない。alpha=None は内生 s*(ρ)、値指定は較正 override。
    """
    if not gate:
        return max(1.0, rho_load)
    s: float = s_star(cond, physics, rho_load) if alpha is None else alpha
    t_go: float = avg_dist_from_depot(cond) / physics.robot.speed
    tc: float = t_carry_s(cond, physics)
    loss_robot: float = min(t_go + physics.robot.exchange_time, tc)   # gate は待ちを T_carry で頭打ちに
    return 1.0 + physics.picker.harvest_rate * ((1.0 - s) * loss_robot + s * tc) / 3600.0


def rho_star_predicted(cond: Condition, physics: PhysicsParams, rho_grid: list[float],
                       self_carry: bool = True, alpha: float | None = None) -> float | None:
    """予測型と gate 型（react+rej）の T_done が交わる負荷 ρ*（§1.6・純関数）。

    rho_grid 上で g(ρ)=T_done(pred)−T_done(gate) の符号反転（負→非負）を探し線形補間。
    self_carry=False（旧記法 α=0）は gate 側も容量飽和＝交差なしで None。alpha=None は内生 s*(ρ)、
    値指定（setup.yaml queueing.self_carry_alpha）は較正 override。grid は config が渡す＝定数を置かない。
    一次近似では ρ* ≈ 1 + p̂(t_go+t_ex)/3600（N・自己運搬率に一次で非依存・§1.6 ④）。
    """
    if not self_carry:
        return None
    g: list[float] = [t_done(cond, physics, r, gate=False) - t_done(cond, physics, r, gate=True, alpha=alpha)
                      for r in rho_grid]
    for k in range(len(rho_grid) - 1):
        if g[k] < 0.0 <= g[k + 1]:                     # pred の完了が gate を上回る＝逆転点
            r0, r1 = rho_grid[k], rho_grid[k + 1]
            return r0 + (r1 - r0) * (-g[k]) / (g[k + 1] - g[k])
    return None


# ---------------------------------------------------------------------------
# 台数の経済学（projects/exp008/04）：待機・Eff 目標からの必要台数と、コスト最適台数。
# すべて純関数・スカラ引数（mmrn と同じ流儀＝cond/physics 非依存でテストに fixture 不要）。
# 停止の課金は境界補正済み＝作業者が実際に手を止める時間だけ数える（doc03 §1.4b と同じ付け替え）。
# ---------------------------------------------------------------------------

def tau_np_s(N: int, R: int, p_hat: float, mu_R: float, *, w_extra_s: float = 0.0,
             t_ex_s: float = 0.0, s: float = 0.0, t_carry: float = 0.0,
             cap_robot_s: float | None = None) -> float:
    """1 箱あたりの非生産（運搬起因）時間 τ_np [s/箱]（doc04 §1.3・全経済式の共通部品）。

    τ_np = (1−s)·(W_q + w_extra + t_ex) + s·T_carry。
    w_extra_s: 配車タイミングのオフセット（反応型= t_go・予測型= 0・doc04 §1.2）。
    s: 自己運搬率（非 gate= 0）。cap_robot_s: gate 族の頭打ち（ロボ側損失を min(·, cap) に
    クランプ・doc03 §1.6 t_done と同形・None= クランプなし）。
    """
    wait_robot: float = mmrn(N, R, p_hat, mu_R)["Wq_s"] + w_extra_s + t_ex_s
    if cap_robot_s is not None:
        wait_robot = min(wait_robot, cap_robot_s)
    return (1.0 - s) * wait_robot + s * t_carry


def l_np(N: int, R: int, p_hat: float, mu_R: float, *, w_extra_s: float = 0.0,
         t_ex_s: float = 0.0, s: float = 0.0, t_carry: float = 0.0,
         cap_robot_s: float | None = None) -> float:
    """非生産（待ち＋交換＋自己運搬）中の平均作業者数 L_np [人]（doc04 §1.3・Little）＝ λ_eff·τ_np/3600。

    ⚠ mmrn の生の L では課金しない——生 L はロボの復路・荷下ろし中も停止に数え約 2 倍過大
    （C2: 432 vs 実測 213 s/箱・doc03 §0.2）。実測対応は N·(wait+ex+carry)_pp/makespan（doc04 §1.3）。
    """
    lam_eff: float = mmrn(N, R, p_hat, mu_R)["lam_eff"]
    return lam_eff * tau_np_s(N, R, p_hat, mu_R, w_extra_s=w_extra_s, t_ex_s=t_ex_s,
                              s=s, t_carry=t_carry, cap_robot_s=cap_robot_s) / 3600.0


def c_total(N: int, R: int, p_hat: float, mu_R: float, c_R: float, c_w: float, *,
            w_extra_s: float = 0.0, t_ex_s: float = 0.0, s: float = 0.0,
            t_carry: float = 0.0, cap_robot_s: float | None = None) -> float:
    """総コスト率（doc04 §1.3）＝ 費用 c_R·R ＋ 労働損失 c_w·L_np [コスト/h]（機械修理工コストモデルの写し）。"""
    return c_R * R + c_w * l_np(N, R, p_hat, mu_R, w_extra_s=w_extra_s, t_ex_s=t_ex_s,
                                s=s, t_carry=t_carry, cap_robot_s=cap_robot_s)


def eff_predicted(N: int, R: int, p_hat: float, mu_R: float, *, w_extra_s: float = 0.0,
                  t_ex_s: float = 0.0, s: float = 0.0, t_carry: float = 0.0,
                  cap_robot_s: float | None = None) -> float:
    """箱効率の解析予測 Eff_pred [-]（doc04 §1.2）＝ h̄/(h̄+τ_np)・h̄=3600/p̂ [s/箱]。

    実測対応は時間重みの eff_pooled（metrics.py・箱等重みの eff は裾に鈍感で対応が粗い）。
    R→∞ の上限は h̄/(h̄+w_extra+t_ex)＝配車方式で決まる天井（反応型は t_go が残る・doc04 §1.2 ④）。
    """
    h_bar: float = 3600.0 / p_hat
    return h_bar / (h_bar + tau_np_s(N, R, p_hat, mu_R, w_extra_s=w_extra_s, t_ex_s=t_ex_s,
                                     s=s, t_carry=t_carry, cap_robot_s=cap_robot_s))


def r_star_w(N: int, p_hat: float, mu_R: float, w_max_s: float, r_max: int, *,
             w_extra_s: float = 0.0) -> int | None:
    """待機許容からの必要台数（doc04 §1.2 平均・解析版）＝ min{R≤r_max: W_q(R)+w_extra ≤ W_max}。

    無ければ None＝台数では満たせない（W_q は R↑ で 0 に落ちるが w_extra は落ちない）。
    """
    for R in range(1, r_max + 1):
        if mmrn(N, R, p_hat, mu_R)["Wq_s"] + w_extra_s <= w_max_s:
            return R
    return None


def r_star_eff(N: int, p_hat: float, mu_R: float, eff_min: float, r_max: int, *,
               w_extra_s: float = 0.0, t_ex_s: float = 0.0) -> int | None:
    """Eff 目標からの必要台数（doc04 §1.2）＝ min{R≤r_max: Eff_pred(R) ≥ eff_min}。無ければ None（方式の天井超え）。"""
    for R in range(1, r_max + 1):
        if eff_predicted(N, R, p_hat, mu_R, w_extra_s=w_extra_s, t_ex_s=t_ex_s) >= eff_min:
            return R
    return None


def r_star_econ(N: int, p_hat: float, mu_R: float, c_R: float, c_w: float, r_max: int, *,
                w_extra_s: float = 0.0, t_ex_s: float = 0.0,
                s_by_r: Mapping[int, float] | None = None, t_carry: float = 0.0,
                cap_robot_s: float | None = None) -> int:
    """経済的に妥当な台数 R*_econ（doc04 §1.3）＝ argmin_{1≤R≤r_max} C_total（同値は小さい R）。

    s_by_r: 方式別の {R: 自己運搬率}（gate 系＝実測 n_self/total_crates か内生 s_star・非 gate＝省略）。
    """
    sbr: Mapping[int, float] = s_by_r or {}
    return min(range(1, r_max + 1),
               key=lambda R: (c_total(N, R, p_hat, mu_R, c_R, c_w, w_extra_s=w_extra_s,
                                      t_ex_s=t_ex_s, s=sbr.get(R, 0.0), t_carry=t_carry,
                                      cap_robot_s=cap_robot_s), R))


def delta_c(N: int, R: int, p_hat: float, mu_R: float, c_R: float, c_w: float, *,
            w_extra_s: float = 0.0, t_ex_s: float = 0.0,
            s_by_r: Mapping[int, float] | None = None, t_carry: float = 0.0,
            cap_robot_s: float | None = None) -> float:
    """限界削減 ΔC(R)＝C_total(R−1)−C_total(R)（doc04 §1.3・R≥2）。>0 で R 台目は得・≤0 で増車打ち切り（逓減）。"""
    sbr: Mapping[int, float] = s_by_r or {}

    def ct(r: int) -> float:
        return c_total(N, r, p_hat, mu_R, c_R, c_w, w_extra_s=w_extra_s, t_ex_s=t_ex_s,
                       s=sbr.get(r, 0.0), t_carry=t_carry, cap_robot_s=cap_robot_s)

    return ct(R - 1) - ct(R)


def r_floor(s_by_r: Mapping[int, float], alpha_max: float) -> int | None:
    """自己運搬フロア R_floor（doc04 §1.4）＝ min{R: s(R,π) ≤ α_max}（実測 s の辞書から・無ければ None）。"""
    ok: list[int] = [R for R, s in s_by_r.items() if s <= alpha_max]
    return min(ok) if ok else None
