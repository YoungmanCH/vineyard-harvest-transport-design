"""手押しの運搬車との比べ、作業体系を選び直した効果、完了時間の補正の有無などの追加の集計。新しいシミュレーションは無し。今ある表と、検証用の 72 圃場条件の記録だけを読む。
usage: review2.py light                    表だけを読む（どこで動かしてもよい）
       review2.py heavy <記録のフォルダ>    公開リポジトリの頭のフォルダで動かす（model/validate.py の読み込みと決まりをそのまま使う）。記録は records/new_run/out
 light 1 手押しの運搬車との直接の比べ（fig_intime.csv。表 tab:time と同じ出し方: 圃場条件 × 人数 2〜6 人ごとの最も短い完了時間の比 → 圃場条件ごとに人数の間の中央値 → 圃場条件の間の中央値）
       2 選び直した設計でのみ、費用が最小の段階が自動化となる圃場条件（records/review/codesign_table_fields.csv。区分は fig_codesign.py と同じ）
       3 損益分岐料金の、式と記録の差。記録の側の完了時間に、8 人以下の補正（pick6.fair_hours）を使う場合と使わない場合（records/theory66/new_out/fee_new_BT.csv）
 heavy 4 設計の選択（数理モデルで選んだ設計の、記録の費用の増加）を、補正を使う場合（原稿の 0.52%）と使わない場合で
       5 収穫速度の見積りが外れた場合: 収穫速度だけが違う圃場条件の対で、片方の記録で費用が最小の設計を、もう片方の記録で評価する（費用の増加、制約を満たさない数）"""
import sys; from pathlib import Path; sys.dont_write_bytecode = True
from collections import defaultdict
import numpy as np, pandas as pd
Q = Path(__file__).resolve().parents[1] / "figures_data"; K = ["W", "H", "training", "spacing", "yield_x", "rate"]
qs = lambda s: f"{s.median():.1f}（{s.quantile(.25):.1f}〜{s.quantile(.75):.1f}）"


def light():
    a = pd.read_csv(Q / "fig_intime.csv"); m = a[a.n.isin([2, 3, 4, 5, 6])]; t7 = pd.read_csv(Q / "unloader_a_table7.csv"); t7 = t7[t7["版"].str.startswith("今")].set_index("way")["全体"]
    def per_field(w, base): z = m[K + ["n", base, w]].dropna().copy(); z["pct"] = 100 * (z[w] / z[base] - 1); return z.groupby(K, as_index=False).pct.median()
    for w in ("handcart", "mech", "follow_mech"): assert abs(per_field(w, "self").pct.median() - t7[w]) < 2e-3, w                    # 表 tab:time と同じ出し方である事
    print("1 手押しの運搬車に対する完了時間の変化（%）。負は短い。中央値（四分位範囲）")
    for w in ("mech", "follow_mech"):
        f = per_field(w, "handcart"); print(f"  {w}: 全体 {qs(f.pct)}  圃場条件 {len(f)}  短い {(f.pct < 0).sum()}  5% 以上短い {(f.pct <= -5).sum()}  収穫速度ごとの中央値 " + "  ".join(f"{r:g} 箱/h {g.pct.median():.1f}（{len(g)}）" for r, g in f.groupby("rate")))
    d = pd.read_csv(Q / "codesign_table_fields.csv"); G = dict(both=["both_same", "both_differ"], only=["only_sure", "only_nofeasible"], neither=["manual_sure", "manual_nofeasible"])
    d["grp"] = d.cat.map({c: g for g, cs in G.items() for c in cs}).fillna("unclass"); d["area"] = d.W * d.H / 1e4; d["y"] = (d.cost_auto / d.cost_manual - 1) * 100
    print("2 選び直した設計でのみ、費用が最小の段階が自動化となる圃場条件（crew_diff ＝ 選び直した設計の作業者の人数 − 変えずに加えた設計の人数。値が在る圃場条件だけ）")
    for fee in (100, 200, 300, 500):
        z = d[(d.fee_robot == fee) & (d.grp != "unclass")]; o = z[z.grp == "only"]; c = o.crew_diff.dropna()
        print(f"  料金 {fee}: 分類できた {len(z)}  うち {len(o)}（{100 * len(o) / len(z):.1f}%）  0.6 ha 以下 {(o.area <= .6).sum()}/{(z.area <= .6).sum()}  0.75 ha 以上 {(o.area > .6).sum()}/{(z.area > .6).sum()}"
              f"  人力で費用が最小の設計の人数の中央値 {o.manual_crew.median():g}（分類できた全体 {z.manual_crew.median():g}）  選び直すと人数が増える {(c > 0).sum()}・減る {(c < 0).sum()}・同じ {(c == 0).sum()}"
              f"  選び直した設計の費用の、人力の最小の費用に対する差の中央値 {o.y.median():.1f}%（最も大きい {o.y.min():.1f}%）")
    f = pd.read_csv(Q / "validation_fee.csv"); print("3 損益分岐料金の、式と記録の差（検証用の 72 圃場条件）"); got = {}
    for nm, c in (("補正を使う（原稿の表）", "記録"), ("補正を使わない", "記録_引いた速さのまま")):
        e = (f["式"] - f[c]).abs(); got[nm] = [round(100 * (e <= x).mean(), 1) for x in (30, 50, 100)]
        print(f"  {nm}: 圃場条件 {e.notna().sum()}  記録の中央値 {f[c].median():.1f} 円/h  差の絶対値の中央値 {e.median():.1f} 円/h  30・50・100 円/h 以内 {got[nm]} %")
    assert got["補正を使う（原稿の表）"][1:] == [69.4, 97.2]                                                                        # 原稿の表 tab:val の値


def heavy(folder):
    R = Path.cwd(); sys.path[:0] = [str(R), str(R / "model")]
    import validate as V; F, P = V.F, V.P
    d, rows, full, trials = V.read_all(Path(folder)); by = defaultdict(list)
    for r in rows: by[r.farm, r.design, r.kappa].append(r)
    by = {k: sorted(rs, key=lambda r: r.rep) for k, rs in by.items()}
    val = {"補正を使う（原稿）": F.options(by, P.fair_hours), "補正を使わない": F.options(by, lambda r: r.hours)}; rec = {n: defaultdict(dict) for n in val}
    for n, v in val.items():
        for x, y in v.items(): rec[n][x[0]][x] = y
    co = lambda v, f, y, s: v[f, *y][1] + v[f, *y][2] * V.price(y[0], s)
    keys = [(f, dd, k, rs[0].body) for (f, dd, k), rs in by.items()]; pick = V.model_choice(keys); res = {}
    print("4 設計の選択（数理モデルで選んだ設計の、記録の費用の増加）")
    for n, v in val.items():
        out = [(not v[f, *x][0], co(v, f, x, s) / co(v, f, e, s) - 1) for (f, s), x in pick.items() for e in [V.best(rec[n][f], f, s)] if x and e]
        t = pd.DataFrame(out, columns=["破り", "損"]); ok = t[~t.破り]; res[n] = 100 * ok.損.mean()
        print(f"  {n}: 組み合わせ {len(pick)}  比べられた {len(t)}  記録で制約を超えた {int(t.破り.sum())}  費用の増加の平均 {res[n]:.2f}%  中央値 {100 * ok.損.median():.2f}%  最大 {100 * ok.損.max():.1f}%")
    assert abs(res["補正を使う（原稿）"] - 0.52) < 0.005                                                                           # 原稿の値
    g = defaultdict(list)
    for f in full: g[f.W, f.H, f.training, f.spacing, f.yield_x].append(f)
    pairs = [sorted(x, key=lambda f: f.rate) for x in g.values() if len(x) == 2]; v = val["補正を使う（原稿）"]; r_ = rec["補正を使う（原稿）"]
    print(f"5 収穫速度だけが違う圃場条件の対 {len(pairs)}  収穫速度の組 {sorted({(a.rate, b.rate) for a, b in pairs})}（3 つ以上そろう組 {sum(len(x) > 2 for x in g.values())}）")
    for nm, flip in (("低い収穫速度で選び、高い収穫速度の圃場条件で使う", False), ("高い収穫速度で選び、低い収穫速度の圃場条件で使う", True)):
        out = []
        for a, b in pairs:
            est, true = (b, a) if flip else (a, b)
            for s in V.FEES:
                x = V.best(r_[est], est, s); e = V.best(r_[true], true, s)
                if not x or not e: out.append(dict(料金=s, 状態="選べない")); continue
                if (true, *x) not in v: out.append(dict(料金=s, 状態="記録なし", 選んだ人数=x[1].N, 最良の人数=e[1].N)); continue
                out.append(dict(料金=s, 状態="比べた" if v[true, *x][0] else "制約を満たさない", 損=co(v, true, x, s) / co(v, true, e, s) - 1, 同じ設計=x == e, 選んだ人数=x[1].N, 最良の人数=e[1].N))
        t = pd.DataFrame(out); c = t[t.状態 == "比べた"]; assert not len(c) or c.損.min() > -1e-9                                  # 最良の設計より安くはならない
        print(f"  {nm}: 対 × 料金 {len(t)}  {t.状態.value_counts().to_dict()}")
        if len(c): print(f"    比べた物の費用の増加: 中央値 {100 * c.損.median():.1f}%  四分位範囲 {100 * c.損.quantile(.25):.1f}〜{100 * c.損.quantile(.75):.1f}%  平均 {100 * c.損.mean():.1f}%  最大 {100 * c.損.max():.1f}%  同じ設計 {int(c.同じ設計.sum())}")
        print("    人数の中央値（選んだ設計・最良の設計）", t.groupby("状態")[["選んだ人数", "最良の人数"]].median().to_dict("index"))
        print(t.assign(n=1).pivot_table(index="料金", columns="状態", values="n", aggfunc="sum", fill_value=0).to_string())
        if len(c): print("    料金ごとの費用の増加の中央値（%）", (100 * c.groupby("料金").損.median()).round(1).to_dict())
    same = [co(v, f, V.best(r_[f], f, s), s) for f in full[:3] for s in V.FEES if V.best(r_[f], f, s)]; assert all(np.isfinite(same))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "light": light()
    elif len(sys.argv) == 3 and sys.argv[1] == "heavy": heavy(sys.argv[2])
    else: raise SystemExit(__doc__)
