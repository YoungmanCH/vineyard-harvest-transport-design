# aggregate/

Scripts that aggregate the simulation records into the tables of `figures_data/` and draw the figures of the paper from these tables.

シミュレーションの記録を `figures_data/` の表に集計する台本と、その表から論文の図を描く台本です。

These files are copies of the scripts that were used for the paper. Only the import lines and the lines that give the location of the files read and written were changed; the calculations were not changed (two further edits are listed under "Notes"). The comments are in Japanese and contain working names: "tree8" is a working copy of this repository, and "計画書" with a section number refers to an internal plan. Run all commands from the top folder of the repository. Tables are read from `figures_data/`, and everything the scripts write goes to `aggregate/out/`, so that the published tables are never overwritten.

これらのファイルは、論文に用いた台本の写しです。変えたのは、import の行と、読み書きするファイルの場所を示す行だけで、計算は変えていません（ほかに直した 2 か所は、下の「注意」に挙げます）。コメントは日本語で、作業中の呼び名を含みます（「tree8」はこのリポジトリの作業用の写し、「計画書」と節の番号は内部の計画書を指します）。コマンドは、リポジトリの最上位のフォルダで実行します。表は `figures_data/` から読み、台本が書く物はすべて `aggregate/out/` に出るため、公開している表を上書きしません。

## Scripts that run with this repository alone / このリポジトリだけで動く台本

These scripts need only the tables in `figures_data/`. No simulation and no per-run records are needed.

次の台本は、`figures_data/` の表だけで動きます。シミュレーションも、1 試行ごとの記録も不要です。

| Script | Writes (in `aggregate/out/`) | Figure or table of the paper | Reads (in `figures_data/`) |
|---|---|---|---|
| `fig_autoshare1.py` | `N_autoshare1{,_en}.pdf/.png` | Figure "Share of field scenarios in which automation gives the lowest cost, by the fee of transport robots" | `tab_design.csv`, `fig_payable.csv` (through `fig_ch6.py`) |
| `fig_codesign.py` | `W_codesign{,_en}.pdf/.png`, `W_codesign.csv` (the points of the figure) | Figure "Cost difference from the lowest manual cost when transport robots are added and when the work system is also reselected" | `codesign_table_fields.csv` |
| `fig_designmap.py` | `T_designmap{,_en}.pdf/.png` | Figure "Required number of transport robots by load capacity and travel speed" | `sim_map_speed_load.csv` |
| `tabresult.py` | `tab_guide.csv`, `tab_time.csv` | Table "Median numbers of pickers and transport robots in the fields in which the automated level gives the lowest cost" (`tab_guide.csv`; `figures_data/tab_guide.csv` holds the same values with English column names) | `fig_intime.csv`, `tab_design.csv`, `fig_payable.csv` |
| `fig_ch6.py` | `M_intime.csv`, `N_autoshare_a.csv`, `N_autoshare_b.csv`, `O_timechange.csv`, and figures that are not used in the current manuscript | Text (conditions under which the harvest is completed within the deadline; shares of fields in which automation gives the lowest cost) | `fig_intime.csv`, `tab_design.csv`, `fig_payable.csv` |
| `fig_timechange.py` | `O_timechange_panels.csv`, and a figure that is not used in the current manuscript | The values for all fields agree with the table "Change in completion time relative to self-transport for each means of transport" | `fig_intime.csv`, `unloader_a_table7.csv` |
| `fig_feediff.py` | `P_feediff.csv`, and a figure that is not used in the current manuscript | Rows of the break-even rental fee in the table "Accuracy of the predictions of the mathematical model against the simulation" | `validation_fee.csv` |
| `review2.py light` | prints only | Comparison with hand carts (text), fields in which automation gives the lowest cost only in the reselected design (text), and the difference in the break-even rental fee with and without the correction of the completion time (top `README.md`, "Notes on the validation") | `fig_intime.csv`, `unloader_a_table7.csv`, `codesign_table_fields.csv`, `validation_fee.csv` |

```bash
uv run python aggregate/fig_autoshare1.py
uv run python aggregate/fig_codesign.py
uv run python aggregate/fig_designmap.py
uv run python aggregate/tabresult.py
uv run python aggregate/fig_ch6.py
uv run python aggregate/fig_timechange.py
uv run python aggregate/fig_feediff.py
uv run python aggregate/review2.py light
```

`M_intime.csv`, `N_autoshare_a.csv`, `N_autoshare_b.csv`, `O_timechange_panels.csv` and `P_feediff.csv` written in `aggregate/out/` are identical to the files of the same names in `figures_data/`. The figures use the fonts Arial (English) and Hiragino Sans (Japanese); where a font is not installed, matplotlib substitutes another one and the values are not affected.

`aggregate/out/` に出る `M_intime.csv`・`N_autoshare_a.csv`・`N_autoshare_b.csv`・`O_timechange_panels.csv`・`P_feediff.csv` は、`figures_data/` の同じ名前のファイルと一致します。図の字体は Arial（英語）と Hiragino Sans（日本語）で、字体が無い環境では matplotlib が別の字体で描き、値は変わりません。

## Scripts that need the records of Experiment 1 / 実験 1 の記録が要る台本

These scripts need the per-run records of Experiment 1 (`run_validation.py`), which are not included in this repository, or the files `time.csv` and `need.csv` that `model/validate.py score <records> <out>` writes from them.

次の台本は、実験 1 の 1 試行ごとの記録（`run_validation.py`。このリポジトリには含まれていません）か、記録から `model/validate.py score <記録> <出力>` が書く `time.csv`・`need.csv` が要ります。

| Script | Command | Result | Paper |
|---|---|---|---|
| `crate_count_check.py` | `python aggregate/crate_count_check.py <out>/time.csv` | Accuracy of the completion time with the number of crates of the simulation records and with that of the equation of the paper (prints only) | Top `README.md`, "Notes on the validation" |
| `review2.py heavy` | `python aggregate/review2.py heavy <records>` | Selection of designs with and without the correction of the completion time; effect of a wrong estimate of the picking rate (prints only) | Text; top `README.md`, "Notes on the validation" |
| `rep_stability.py` | `python aggregate/rep_stability.py <out>/time.csv` | Variation of the measures of Experiment 2 between the three replicates of the validation fields (prints only) | Text |
| `search_rho.py` | `python aggregate/search_rho.py <out>` | Search for the required number starting from the level of the model, and relation between the load ratio and the dwell time (`search_rho_*.csv`) | Text |

`model/baseline_compare.py` (the three equations compared with the proposed model) also needs these records; it is described in the top `README.md`.

提案するモデルと比べた 3 つの式の台本 `model/baseline_compare.py` も、この記録が要ります（最上位の `README.md` を参照）。

## Scripts that cannot be run with this repository / このリポジトリでは動かせない台本

These scripts are included to show how the tables were made. They need the per-run records of Experiments 2 to 4, intermediate files that are not included, or both. The records of Experiments 2 to 4 can be produced with `run_final_a.py`, `run_final_b.py` and `run_final_extra.py`, but part of the published values was computed from re-runs made after corrections to the simulator, which the scripts read from a separate folder (`../f35/…` in the scripts); the correspondence between these folders and the output of the run scripts is not documented here.

次の台本は、表の作り方を示すために含めています。実験 2〜4 の 1 試行ごとの記録、このリポジトリに含まれていない中間のファイル、またはその両方が要ります。実験 2〜4 の記録は `run_final_a.py`・`run_final_b.py`・`run_final_extra.py` で作れますが、公開している値の一部は、シミュレーターの修正の後に実行し直した記録（台本の中の `../f35/…`）から計算しており、そのフォルダと実行の台本の出力との対応は、ここには記していません。

| Script | Table in `figures_data/` | Figure or table of the paper | Needs |
|---|---|---|---|
| `intime.py` (uses `shortage.py`) | `fig_intime.csv` | Source of the table "Change in completion time relative to self-transport for each means of transport" and of `M_intime.csv`, `O_timechange_panels.csv` | Records of Experiment 2 (`compare`) |
| `shortage.py` | None directly (`tab_shortage.csv`, `tab_crew_window.csv` and two intermediate files) | — | Records of Experiment 2 (`compare`) |
| `shortage_fee.py`, `figdata3.py` | None directly (intermediate files read by `figdata4.py`) | — | Records of Experiment 2 (`compare`) |
| `figdata4.py` | `fig_payable.csv` | Table "Upper limits of the rental fee of transport robots" | Output of `figdata3.py` and `shortage_fee.py`; `fig_fleet.csv`, `fig_fee.csv` |
| `stages6.py` | None directly (intermediate file read by `figdata.py`) | — | Records of Experiment 3 |
| `figdata.py` | `fig_fleet.csv` | — | Records of Experiment 2 and the output of `stages6.py` |
| `codesign_table.py` (uses `fee_common.py`) | `codesign_table_fields.csv`; `codesign_table.csv` (the published file holds selected rows with English names) | Figure "Cost difference from the lowest manual cost when transport robots are added and when the work system is also reselected" | Two intermediate files of Experiment 3 that are not included (`lease6.pkl`, `tab_codesign.csv`) |
| `run_exp4.py` | — (simulation runs; `python aggregate/run_exp4.py count` prints the number of runs without running them) | Experiment 4 (re-run, and the grid of travel speed and load capacity) | The simulator of this repository |
| `score_exp4.py` | `sim_map_speed_load.csv` (the published file holds the first five columns) | Figure "Required number of transport robots by load capacity and travel speed" | Records written by `run_exp4.py`; tables of the model side (`aggregate/designmap/*.csv`) that are not included |

## Not included / 含まれていない物

The following are not in this repository; only the resulting tables are provided.

- The scripts that select and evaluate the designs of Experiment 3 with congestion and write `fig_fee.csv`, `fig_stage.csv`, `tab_design.csv` and the two intermediate files read by `codesign_table.py`.
- The scripts that write `fig_cover.csv`, `unloader_a_table7.csv`, `handling_split.csv`, `R_sim.csv` and `V_rho.csv` (for `V_rho.csv`, the columns are computed from the `time.csv` written by `model/validate.py score`; see the top `README.md`).
- The table and the records of the 24 fields in which the picker conditions were varied (upper half of the table "Effects of varying the picker conditions and the constraints"); for these, the aggregated table is not provided either.
- The steps that renamed the columns of `tab_guide.csv`, `codesign_table.csv`, `tab_baseline.csv` and `sim_map_speed_load.csv` into English; these were done by hand.

次の物は、このリポジトリに含まれておらず、結果の表だけを置いています。実験 3 の設計を混雑のある条件で選定・評価して `fig_fee.csv`・`fig_stage.csv`・`tab_design.csv` と `codesign_table.py` が読む 2 つの中間のファイルを書く台本。`fig_cover.csv`・`unloader_a_table7.csv`・`handling_split.csv`・`R_sim.csv`・`V_rho.csv` を書く台本（`V_rho.csv` の列は、`model/validate.py score` が書く `time.csv` から計算した値です）。作業者の条件を変えた 24 圃場の表と記録（表「作業者の条件と制約を変えた場合の影響」の上半分。集計した表も含まれていません）。`tab_guide.csv`・`codesign_table.csv`・`tab_baseline.csv`・`sim_map_speed_load.csv` の列の名前を英語に直す手順（手作業で行いました）。

## Notes / 注意

- Apart from import lines and file locations, two lines were edited. In `fig_designmap.py`, the check of the column `complete` was removed from the `assert`, because the published `sim_map_speed_load.csv` does not have this column. In `score_exp4.py`, the two thresholds that were read from a module that is not included are written as numbers (0.90 and 0.05).
- `figdata.py` and `figdata4.py` use the earlier version of the model (`model/fitted.py`), as they did when the tables were made.
- `tab_design.csv`, `fig_fee.csv` and `fig_stage.csv` hold the rows in which hand carts are treated as already owned (`fee_handcart` = 0), which is the cost form of the paper.

import の行とファイルの場所のほかに直したのは、2 行です。`fig_designmap.py` では、公開している `sim_map_speed_load.csv` に `complete` の列が無いため、`assert` からこの列の確認を外しました。`score_exp4.py` では、含まれていないモジュールから読んでいた 2 つの線（0.90 と 0.05）を、数値で書きました。`figdata.py` と `figdata4.py` は、表を作った時と同じく、前の版の式（`model/fitted.py`）を使います。`tab_design.csv`・`fig_fee.csv`・`fig_stage.csv` は、手押しの運搬車を所有済み（`fee_handcart` ＝ 0）とする行で、論文の費用の形です。
