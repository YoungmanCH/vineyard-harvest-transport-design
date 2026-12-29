"""「合わせて選ぶ（統合設計）」と「人力の最安の作業体系に機械を加えるだけ」の導入の判断を、実験 3 の 407 圃場を母集団に固定して、重ならない区分に分ける。
usage（cwd は公開コード P）: codesign_table.py > codesign_table.log   → codesign_table.csv（料金ごとの表）・codesign_table_fields.csv（圃場 × 料金の区分）・codesign_table_sig.csv（最安と、差を区別できた数）
 残っている表を読むだけ。シミュレーションは回さない。既存のファイルは書き換えない。条件: 完了期限 80 h・滞留 4 h、手押し 0 円、順 0 の 407 圃場、相手は「人力の最安から 1% 以内」。
 元 1: ../../lease6.pkl「段階」（lease6.py 40〜44 行）＝ 統合設計の側。種類ごとに選定（回 1・2）の最安を取り、評価（回 3〜7）の費用が最小の種類の段階。その設計が評価で 1 回でも制約を外れると「未決」。
       費用_人力・費用_自動化 ＝ その段階の、評価の 5 回とも制約を満たす設計の費用の最小（M・A*）。「決まる」＝ 次に安い別の段階との差が、5 回の 97.5% 信頼区間で 0 と区別できる。
 元 2: ../../tab_codesign.csv（lease7.py codesign() 13〜31 行）＝ 加えただけの側との比べ。料金 50・100・200・300・500 円/h が在る。gain ＝（b − a）÷ b。a ＝ 合わせて選んだ自動化の設計の費用、b ＝ 加えただけの設計の費用。a・b そのものは無い。
 加えただけの費用の下限: both_keep が真なら a ≧ A*、よって b ≧ A* ÷（1 − gain）＝ b_low（fee_2_codesign.py と同じ）。b の上限は、どの表からも出せない。
 区分（1 圃場 1 つ。上から順に当てる）:
  infeasible        統合設計の側に、制約を満たす設計が選定で 1 つも無い（段階「守れない」）
  und_integrated    統合設計の側で費用が最小の設計が、評価で制約を外れた（段階「未決」）。tab_codesign に無い圃場（人力の設計が選定に無い）も、ここか上に入る
  --- 以下、統合設計では自動化が最小（段階「自動化」）---
  only_nofeasible   加えただけの自動化の設計に、選定で制約を満たす候補が無い（state「相手が無い」）
  only_sure         比べられて（state ok・both_keep 真）、b_low > M。加えただけでは自動化が最小にならない事が確か
  both_same         比べられて、2 つの設計が同じ（same_design 真）。2 つの方式の判断は同じ
  both_differ       比べられて、設計は違い、b_low ≦ M。a ＝ A* と置けば両方式で自動化が最小。a > A* なら入れ替わり得る（確かめられない）
  und_auto_*        比べられない（_viol ＝ 比べた 2 つのどちらかが評価で制約を外れた、_noeval ＝ どちらかに評価の記録が無い）
  --- 以下、統合設計では人力が最小（段階「人力」）---
  manual_nofeasible 加えただけの自動化の設計に候補が無い → 人力のまま
  manual_sure       比べられて、b_low ≧ M。加えただけでも自動化が最小にならない事が確か
  reverse_possible  比べられて、b_low < M。加えただけなら自動化が最小かもしれない（b の上限が無いので確かめられない。a ＝ A* と置けば逆向き）
  und_manual_*      比べられない（上と同じわけ）"""
from fee_common import *
FEES = [50, 100, 200, 300, 500]
s, _ = lease6(); s = s[(s.期限 == 80) & (s.待ち == 4) & (s.順 == 0) & (s.手押し == 0) & s.料金.isin(FEES)].rename(columns=dict(E, 料金="fee_robot")); assert s.groupby(K).ngroups == 407 and len(s) == 407 * len(FEES)
assert not (s.段階 == "機械化").any() and not (s.元の段階 == "機械化").any()      # 機械化が最小の圃場は無い → 機械化の列は要らない
c = pd.read_csv(Q / "tab_codesign.csv"); c = c[(c.fee_handcart == 0) & (c.rival == "1% 以内") & c.fee_robot.isin(FEES)]; assert c.groupby(K).ngroups == 405 and len(c) == 405 * len(FEES) and not (c.state == "合わせる側が無い").any()
m = s.merge(c[K + ["fee_robot", "state", "gain", "significant", "same_design", "both_keep", "crew_diff", "manual_crew"]], on=K + ["fee_robot"], how="left"); assert len(m) == len(s)
m["M"] = m[["費用_人力", "費用_機械化"]].min(axis=1); m["A"] = m.費用_自動化; m["b_low"] = m.A / (1 - m.gain); keep = m.both_keep.astype(str) == "True"; same = m.same_design.astype(str) == "True"; cmp_ = (m.state == "ok") & keep


def cat(r, ok, sm):
    if r.段階 == "守れない": return "infeasible"
    if r.段階 == "未決": return "und_integrated"
    assert r.段階 in ("自動化", "人力") and isinstance(r.state, str), r
    t = "auto" if r.段階 == "自動化" else "manual"
    if r.state == "相手が無い": return "only_nofeasible" if t == "auto" else "manual_nofeasible"
    if not ok: return f"und_{t}_" + ("noeval" if r.state == "評価なし" else "viol")
    assert r.A == r.A, r                                                             # 比べられたなら、評価で制約を満たす自動化の設計が在る
    if t == "auto":
        if r.M == r.M and r.b_low > r.M: return "only_sure"
        return "both_same" if sm else "both_differ"
    return "manual_sure" if r.b_low >= r.M else "reverse_possible"


m["cat"] = [cat(r, o, q) for r, o, q in zip(m.itertuples(), cmp_, same)]
ORDER = ["manual_sure", "manual_nofeasible", "both_same", "both_differ", "only_sure", "only_nofeasible", "reverse_possible", "und_integrated", "und_auto_viol", "und_auto_noeval", "und_manual_viol", "und_manual_noeval", "infeasible"]
t = m.groupby("fee_robot").cat.value_counts().unstack(fill_value=0).reindex(columns=ORDER, fill_value=0); assert (t.sum(axis=1) == 407).all()
print("区分ごとの圃場の数（各行の計は 407）"); print(t.assign(計=t.sum(axis=1)).T.to_string())
g = pd.DataFrame(index=t.index)
g["人力のまま"] = t.manual_sure + t.manual_nofeasible; g["両方式で導入"] = t.both_same + t.both_differ; g["　うち 2 つの設計が同じ"] = t.both_same; g["　うち設計が違う（入れ替わりは確かめられない）"] = t.both_differ
g["統合設計でのみ導入（確実）"] = t.only_sure; g["加えただけでは制約を満たす自動化の設計が無い（統合設計では自動化が最小）"] = t.only_nofeasible; g["逆向きの可能性"] = t.reverse_possible
g["判定不能"] = t[[x for x in ORDER if x.startswith("und_")]].sum(axis=1); g["　統合設計の最小の設計が評価で制約を外れた"] = t.und_integrated; g["　比べた設計が評価で制約を外れた"] = t.und_auto_viol + t.und_manual_viol; g["　評価の記録が無い"] = t.und_auto_noeval + t.und_manual_noeval
g["制約を満たす設計が無い"] = t.infeasible; g["計"] = g[["人力のまま", "両方式で導入", "統合設計でのみ導入（確実）", "加えただけでは制約を満たす自動化の設計が無い（統合設計では自動化が最小）", "逆向きの可能性", "判定不能", "制約を満たす設計が無い"]].sum(axis=1); assert (g.計 == 407).all()
# 「うち、差を区別できた圃場」: 統合設計で自動化が最小の圃場のうち、次に安い段階との差を区別できた数（lease6 の「決まる」）。only_sure では、2 つの設計の費用の差（gain）を区別できた数（significant）も
sure = m.決まる.astype(float).fillna(0) > 0; sg = m.significant.fillna(0) > 0
for name, cs in (("両方式で導入", ["both_same", "both_differ"]), ("統合設計でのみ導入（確実）", ["only_sure"]), ("加えただけでは…設計が無い", ["only_nofeasible"])): g[f"{name}: うち次点の段階との差を区別できた"] = m[m.cat.isin(cs) & sure].groupby("fee_robot").size().reindex(g.index, fill_value=0)
g["統合設計でのみ導入（確実）: うち 2 つの設計の費用の差を区別できた"] = m[(m.cat == "only_sure") & sg].groupby("fee_robot").size().reindex(g.index, fill_value=0)
g["統合設計でのみ導入（確実）: うち費用の減少 5% 以上"] = m[(m.cat == "only_sure") & (m.gain >= .05)].groupby("fee_robot").size().reindex(g.index, fill_value=0)
print("\n表（母集団 407 圃場）"); print(g.T.to_string()); g.T.to_csv(O_ / "codesign_table.csv")
print("\n統合設計でのみ導入の幅: 下限 ＝ only_sure ＋ only_nofeasible、上限 ＝ 下限 ＋ both_differ（設計が違う圃場の全部が入れ替わるとした時）"); print(pd.DataFrame(dict(下限=t.only_sure + t.only_nofeasible, 上限=t.only_sure + t.only_nofeasible + t.both_differ)).T.to_string())

# 原稿の数字との対応
print("\n原稿の数字との対応"); y = m[cmp_]; au = m.段階 == "自動化"
r = pd.DataFrame({
    "A_自動化が最小_407": m[au].groupby("fee_robot").size(),                                    # 327（6.3.1 節・表 tab:guide・図 12(a)）
    "B_比べられた_405のうち": y.groupby("fee_robot").size(),                                    # 391・391・388
    "C_比べられた圃場で_A小なりM": y[y.A < y.M].groupby("fee_robot").size(),                      # 317・86・19（未決を含む）
    "D_比べられた圃場で_段階が自動化": y[y.段階 == "自動化"].groupby("fee_robot").size(),            # 317・78・7
    "E_C のうち_b_low大なりM": y[(y.A < y.M) & (y.b_low > y.M)].groupby("fee_robot").size(),      # 10・23・5
    "F_D のうち_b_low大なりM": y[(y.段階 == "自動化") & (y.b_low > y.M)].groupby("fee_robot").size(),  # ＝ only_sure
    "G_D のうち_人数が違う": y[(y.段階 == "自動化") & (y.crew_diff != 0)].groupby("fee_robot").size(),   # 59・29・4
    "H_A のうち比べられない": m[au & ~cmp_].groupby("fee_robot").size(),
    "I_C のうち未決": y[(y.A < y.M) & (y.段階 == "未決")].groupby("fee_robot").size()}).reindex(FEES).fillna(0).astype(int); print(r.T.to_string())
print("A − D ＝ H の内訳（統合設計では自動化が最小だが、加えただけの側と比べられない圃場）"); print(m[au & ~cmp_].groupby("fee_robot").cat.value_counts().unstack(fill_value=0).T.to_string())
print("tab_codesign.csv に無い 2 圃場（人力の設計が選定に 1 つも無い）"); print(m[m.state.isna()][K + ["fee_robot", "段階", "元の段階", "種類", "費用_人力", "費用_自動化"]].drop_duplicates(K + ["段階"]).to_string())
print("統合設計で自動化が最小で、人力の費用（評価で制約を満たす物）が無い圃場"); print(m[au & m.M.isna()][K + ["fee_robot", "state", "both_keep", "same_design", "gain", "cat"]].to_string())
print("only_nofeasible・manual_nofeasible の圃場"); print(m[m.cat.isin(["only_nofeasible", "manual_nofeasible"])][K + ["fee_robot", "cat", "manual_crew", "種類", "費用_人力", "費用_自動化", "決まる"]].round(2).to_string())
print("reverse_possible の圃場"); print(m[m.cat == "reverse_possible"][K + ["fee_robot", "gain", "significant", "same_design", "crew_diff", "M", "A", "b_low"]].round(3).to_string())

# 4. 「最安の設計」と「差を区別できた設計」（原稿 6.3.1 節の 3.7・2.9・1.8%、68・54・29%。lease6.py 58 行の出力と同じ数え方）
z = m[au].assign(save=lambda d: 1 - d.費用 / d.費用_人力)
q = z.groupby("fee_robot").agg(automated=("save", "size"), with_manual_cost=("save", "count"), saving_median_pct=("save", lambda x: round(100 * x.median(), 2)), gap_distinguished=("決まる", lambda x: int(x.astype(float).sum()))); q["not_distinguished"] = q.automated - q.gap_distinguished; q["distinguished_pct"] = (100 * q.gap_distinguished / q.automated).round(1); q["not_distinguished_pct"] = (100 - q.distinguished_pct).round(1)
print("\n自動化が最小の圃場（407 のうち）と、次に安い段階との差を 97.5% 信頼区間で区別できた圃場"); print(q.to_string()); q.to_csv(O_ / "codesign_table_sig.csv")
f = pd.read_csv(Q / "N_autoshare_a.csv"); f = f[(f.g == -1) & f.fee_robot.isin(FEES)].set_index("fee_robot"); assert (f.automated == q.automated).all() and (f.automated_significant == q.gap_distinguished).all(); print("確かめ: figs_ch6/N_autoshare_a.csv の automated・automated_significant と一致")
m.rename(columns={"段階": "stage_all", "元の段階": "stage_all_raw", "種類": "kind_all", "費用": "cost_all", "費用_人力": "cost_manual", "費用_機械化": "cost_mech", "費用_自動化": "cost_auto", "決まる": "gap_distinguished"})[K + ["fee_robot", "cat", "stage_all", "stage_all_raw", "kind_all", "cost_all", "cost_manual", "cost_mech", "cost_auto", "gap_distinguished", "state", "both_keep", "same_design", "manual_crew", "crew_diff", "gain", "significant", "b_low"]].round(4).to_csv(O_ / "codesign_table_fields.csv", index=False)
