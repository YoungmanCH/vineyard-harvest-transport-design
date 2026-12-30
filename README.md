# vineyard-harvest-transport-design

Simulator and mathematical model for the integrated design of harvest and transport work systems, and of levels of mechanisation and automation, in hand-harvested vineyards.

手収穫の葡萄園を対象に、収穫と運搬の作業体系と、機械化・自動化の段階を合わせて設計するためのシミュレーターと数理モデルです。

> The accompanying paper is in preparation. This repository is a pre-release: contents may change. It is released under the MIT License (see `LICENSE`).
> 論文は準備中です。公開前の版で、内容は変わることがあります。ライセンスは MIT ライセンスです（`LICENSE` を参照）。

## What it does / できること

Pickers harvest along the rows, fill crates, and the crates are carried to a collection point. The simulator compares who carries them: the pickers themselves, handcarts, a driven carrier, a remotely operated carrier, a following robot, or an autonomous robot with or without a crate-handling mechanism. The *Human–Machine Load-Ratio Transport Design Model* estimates the harvest completion time, the maximum crate dwell time, the required number of machines and the break-even rental fee without running the simulator.

作業者が畝に沿って収穫し、箱に入れ、集荷拠点まで運ぶ作業を扱います。自分で運ぶ、手押しの運搬車、人が運転する運搬車、遠隔操作、追従ロボット、自律走行ロボット（荷役機構の有無）を比べられます。数理モデル「人・機械負荷比に基づく運搬設計モデル」は、シミュレーションを実行せずに、収穫の完了時間、箱の滞留時間の最大値、必要台数、損益分岐料金を見積もります。

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.

```bash
uv sync
uv run python quickstart.py     # one small field: simulator and model side by side
uv run python -m app            # control screen in your browser (http://127.0.0.1:8765/, this computer only)
uv run pytest tests/test_cea02_milkrun.py -k golden   # same results as the conference-paper version (under a minute)
uv run pytest                   # all tests (more than an hour; run files side by side to shorten it)
```

### Control screen / 操作画面

`python -m app` opens a page where the field, crew, transport means, fees and limits are set on screen or read from a YAML file. The mathematical model answers within a few seconds, without running the simulator; the simulator runs on request, and designs can be compared and saved as CSV. The page is available in English and Japanese (switch at the top right) and sends nothing outside your computer. To add a language, add a column to `app/static/text.json`.

画面で圃場、作業者、運搬手段、料金、上限を決めると、シミュレーションを実行せずに、数理モデルの値が数秒以内に出ます。同じ条件でシミュレーションを動かし、設計を並べて比べ、csv に保存できます。条件は yaml で読み書きできます。計算は手元の PC の中だけで行います。画面の右上で日本語と英語を切り替えられ、`app/static/text.json` に列を足せばほかの言葉も加えられます。

### Estimate page / 目安を計算するページ

`web/` is a page that gives estimates, for one field, to help decide whether to rent a transport robot or to keep the hand carts: the cost and the completion time of both, whether each meets the deadline, and the highest rental fee worth paying. It runs `model/`, `pick6.py` and `run_final_a.py` as they are, in the browser; empty modules take the place of the simulator (`web/tool.py`). Amounts can be in yen or dollars (nothing is converted), and the collection point and the means of transport can be restricted. A required saving can also be entered (0% at first): the highest fee is then the one at which renting costs less by exactly that share. The inputs are not sent anywhere. The Python runtime (Pyodide 314.0.8, with its numpy and pandas) is downloaded from the jsDelivr CDN when the page is opened.

`web/` は、1 枚の畑について、運搬ロボットを借りるか、手押しの運搬車のままかを比べる目安を計算するページです。両方の費用と完了時間、期限に間に合うか、いくらまでなら借りてよいかを示します。`model/`・`pick6.py`・`run_final_a.py` をそのままブラウザの中で動かします（シミュレーターの代わりに空のモジュールを使います。`web/tool.py`）。金額は円かドルで入れます（換算はしません）。箱の置き場と、使える運び方を絞れます。「何 % 安くなるなら借りるか」も入れられます（初めは 0%）。その場合の上限は、費用がちょうどその割合だけ安くなる料金です。入力は外に送りません。Python を動かす部品（Pyodide 314.0.8 と、その numpy・pandas）は、ページを開いた時に配信元（jsDelivr の CDN）から読み込みます。

`web/sim.html` runs the simulator itself in the browser and shows the movement of people and robots. The far edge of the field can be slanted (different row lengths at the two sides), and the collection point, the starting point and impassable spots can be placed on a map. The simulator is not changed (`web/simulate.py` passes these settings from outside; with a rectangular field and everything at the corner, the values are those of `run_final_a.run_one`). Each result is a single run without congestion. The accuracy reported in the paper does not cover slanted fields or impassable spots.

`web/sim.html` は、シミュレーターそのものをブラウザの中で動かし、人とロボットの動きを見せます。左右で畝の長さが違う畑にでき、集荷場、始める場所、通れない所を図の上で置けます。シミュレーターは変えていません（`web/simulate.py` が外から設定を渡します。長方形の畑で全部を隅に置いた時は、`run_final_a.run_one` と同じ値です）。結果は、混雑なしの 1 回の値です。論文の精度は、斜めの畑や通れない所には当てはまりません。

```bash
python -m http.server 8790      # then open http://127.0.0.1:8790/web/
uv run pytest tests/test_web_tool.py    # the page chooses the same designs as model/validate.py
uv run pytest tests/test_web_sim.py     # the page runs the same simulation as run_final_a.run_one
```

## Layout

| Path | Contents |
|---|---|
| `src/sim_rt/` | The simulator: 0.5 s time steps, movement of people and machines, dispatching, congestion |
| `src/domain/`, `src/config/`, `params/` | Field geometry, conditions and their YAML settings |
| `src/sim/`, `src/dispatchers/` | Earlier event-based engine; parts of it are still used by the main simulator |
| `app/` | Control screen (standard-library web server, no extra packages) |
| `model/model.py`, `model/human.py`, `model/machine.py` | The mathematical model of the paper (entry point `model/model.py`). It contains no coefficients fitted to the simulation results |
| `model/EQUATIONS.md` | The equations of the paper and the functions that implement them |
| `model/fee.py` | Required number of machines for a list of designs, and the break-even rental fee |
| `model/screen.py` | Narrowing the candidates for the required number with the model and settling the number with the simulation |
| `run_validation.py`, `model/validate.py` | Experiment 1: simulation runs of the 72 validation fields, and the scoring of the model against their records |
| `model/baseline_compare.py` | Experiment 1: the three equations compared with the proposed model (capacity calculation, finite-source queue, conference-paper equation) and their scoring against the same records |
| `model/fitted.py` | Earlier version of the model with four fitted coefficients. `model/model.py` uses its field geometry, constants and the dwell-time estimates of the means of transport other than crates placed in the row |
| `figures/fig_balance.py` | Computes and draws, from the model alone, the worked example of Eq. (1): the times at which crates are placed and arrive at the collection depot |
| `figures/fig_rho.py` | Draws the figure of the relation between the load ratio and the completion time, from `figures_data/V_rho.csv` |
| `archive/` | Check of the earlier version of the model (`score.py`, `score_lease.py`, and the selected designs and checksums recorded at that time). It is not used in the paper |
| `run_final_a.py`, `run_final_extra.py` | Simulation runs of Experiment 2 (`compare`, `system`) and Experiment 4 (`machine`), and the runs without congestion from which the candidate designs of Experiment 3 are taken (`compare`, `fine`) |
| `run_final_b.py`, `pick6.py`, `choose_k.py` | Experiment 3: selection and evaluation of designs with congestion. The main cost form rents the machines for the harvest season and treats the hand cart as already owned (0 yen); the purchase prices in `pick6.py` belong to the earlier purchase form, kept for reproducibility |
| `run_final_redo.py` | Re-runs, with the same conditions and seeds, of the trials whose results could change after corrections to the simulator |
| `run_cea*.py` | Settings shared by the experiments above |
| `figures_data/` | Data behind the figures and tables of the paper (see the list below) |
| `aggregate/` | Scripts that aggregate the simulation records into the tables of `figures_data/` and draw the figures of the paper from these tables (see `aggregate/README.md`) |
| `tests/` | Tests of the simulator and the control screen. Tests of parts that are not in this repository are skipped (`tests/conftest.py`) |

`archive/` holds the check of the earlier version of the model. The checksums in `archive/fixed.json` and `archive/fixed_lease.json` are those of the files as they were when the check was recorded (then named `model/model.py` and `model/score.py`); the comments and import lines of these files have since been edited, so the checksums no longer match the current files.

`model/` には論文の数理モデルを置いています（入口は `model/model.py`。式と関数の対応は `model/EQUATIONS.md`）。`model/baseline_compare.py` は、提案するモデルと比べた 3 つの式（単純な容量の計算、有限の客の待ち行列、会議論文の式）を計算し、実験 1 の記録と比べる台本です。`aggregate/` には、シミュレーションの記録を `figures_data/` の表に集計する台本と、その表から論文の図を描く台本を置いています（一覧は `aggregate/README.md`）。`archive/` は、前の版の式の確認で、論文では使っていません。`archive/fixed.json`・`archive/fixed_lease.json` の sha256 は、記録した時点のファイル（`model/model.py`・`model/score.py` という名前であった物）の値で、コメントと import の行を直した今のファイルとは一致しません。

## Experiments and data in the paper / 論文の実験とデータ

The paper has four experiments. The scripts in this repository run the simulations of Experiment 1 (the 72 validation fields; the script for the 72 development fields is not included) and of Experiments 2 to 4; they write one JSON line per trial under `results/validation/` (Experiment 1) and `results/final_a/` (Experiments 2 to 4).

```bash
uv run python run_validation.py count           # Experiment 1: number of conditions (72 validation fields, 3 replicates), without running them
uv run python run_validation.py run 8 0 1       # Experiment 1: all designs without congestion (8 trials side by side; 0 1 = machine 0 of 1)
uv run python run_final_a.py count              # Experiments 2 to 4: number of trials in each table, without running them
uv run python run_final_a.py run compare 8 0 1  # Experiment 2: all designs without congestion (8 trials side by side; 0 1 = machine 0 of 1)
uv run python run_final_a.py run system 8 0 1   # Experiment 2: field conditions and robot assignment
uv run python run_final_a.py run machine 8 0 1  # Experiment 4: performance of the transport robots
```

`figures_data/` holds the values behind the figures and tables of the paper. The scripts that aggregate the simulation records into these tables and draw the figures are in `aggregate/`. `aggregate/README.md` lists, for each script, the table it writes, the figure or table of the paper, the input it needs and whether it runs with this repository alone. The scripts that draw the three figures of the results of Experiments 3 and 4 run with the tables of `figures_data/` alone. The scripts for some of the tables are not included; they are listed in `aggregate/README.md`, and for these tables only the aggregated values are provided.

論文の実験は 4 つです。このリポジトリの台本で、実験 1〜4 のシミュレーションを実行できます（実験 1 は `run_validation.py` で検証用の 72 圃場。検討用の 72 圃場の台本は含まれていません。実験 2〜4 は `run_final_a.py` ほか）。`figures_data/` には、論文の図表の元になった値を置いています。シミュレーションの記録からこれらの表を集計する台本と、図を描く台本は、`aggregate/` に置いています。`aggregate/README.md` に、台本ごとに、書く表、論文の図表、必要な入力、このリポジトリだけで動くかを示します。実験 3・4 の結果の 3 つの図を描く台本は、`figures_data/` の表だけで動きます。一部の表は、作る台本が含まれていません。その表は `aggregate/README.md` に挙げており、集計済みの値だけを置いています。

| File in `figures_data/` | Figure or table in the paper |
|---|---|
| `Q_balance.csv` | Not used in a figure of the current manuscript. Source of the values of the worked example of Eq. (1) in the text: times at which crates are placed and arrive at the collection depot with sufficient and with insufficient machines (values of the mathematical model; recomputed by `figures/fig_balance.py`) |
| `R_sim.csv` | Fig. 6: simulation snapshots of three harvesting procedures (the selected times and the progress of the harvest) |
| `tab_baseline.csv` | Table 9: shares of the predictions of the proposed model and of three equations (capacity calculation, finite-source queue, conference-paper equation) that agree with the simulation, and of the proposed model with one quantity simplified (Experiment 1; shares as fractions). The rows of the proposed model for the required number are also the source of Table 8 |
| `drop_gap.csv` | Text (accuracy of the model): shares of agreement with the simulation of the full model and of the model without the distance between crates, for each harvesting procedure (Experiment 1; shares as fractions; an analysis added after the validation results had been obtained; written by `model/drop_gap.py`) |
| `validation_fee.csv` | Table 8, rows of the break-even rental fee: one row per validation field (Experiment 1) with the break-even rental fee of the mathematical model (`式`) and of the simulation (`記録`; `記録_引いた速さのまま` is the value without the correction of the completion time described under "Notes on the validation"), the lowest cost without transport robots (`相手_記録`, `相手_式`) and the designs (`設計_記録`, `設計_式`) |
| `P_feediff.csv` | Not used in a figure of the current manuscript. Distribution of the difference in the break-even rental fee between the mathematical model and the simulation, from which the shares within 50 and 100 yen/h in Table 8 are counted (Experiment 1) |
| `V_rho.csv` | Fig. 7: relation between the human–machine load ratio ρ and the completion time, and prediction error (the errors are not drawn; their values are quoted in the text) (Experiment 1, procedure in which crates are placed in the row; drawn by `figures/fig_rho.py`) |
| `fig_intime.csv` | Shortest completion time by field, number of people and means of transport (Experiment 2), from which the next three files are computed |
| `unloader_a_table7.csv` | Table 10: change in completion time relative to self-transport for each means of transport |
| `O_timechange_panels.csv` | Not used in a figure of the current manuscript. Change in completion time relative to self-transport by number of people and by picking rate; the values for all fields are those of Table 10 |
| `M_intime.csv` | Text: conditions under which the harvest is completed within the deadline |
| `handling_split.csv` | Not used in a figure or table of the current manuscript. Decomposition of the effect of automating loading and unloading (Experiment 1) |
| `fig_cover.csv` | Table 11: reduction in the number of people possible at the same completion time with transport robots with a loading and unloading mechanism (Experiment 2) |
| `tab_design.csv` | Lowest-cost design of each field for each fee of transport robots, with hand carts treated as already owned (`fee_handcart` = 0) (Experiment 3). Source of `tab_guide.csv` and `N_autoshare_a.csv` |
| `tab_guide.csv` | Table 12: numbers of pickers and machines in the lowest-cost automated designs (Experiment 3). Columns: block size; fields in which automation gives the lowest cost at fees of 50, 100, 200 and 300 yen/h (count/total and share); break-even rental fee (median, quartiles in parentheses, n); pickers/machines at picking rates of 1.5, 3.5 and 8.5 crates/h (n) |
| `N_autoshare_a.csv` | Fig. 8: share of field scenarios in which automation gives the lowest cost, by the fee of transport robots (Experiment 3; one panel, drawn by `aggregate/fig_autoshare1.py`) |
| `N_autoshare_b.csv` | Not drawn in a figure of the current manuscript. Break-even rental fee of each field (its median and quartiles are in Tables 12 and 13) (Experiment 3) |
| `fig_stage.csv` | Table 14, rows of the constraints: numbers of fields by lowest-cost level for each completion deadline (`due_h`), upper limit on the crate dwell time (`hold_h`) and fee of transport robots (Experiment 3; the table shows `automated` and, in its note, `infeasible` at 100 yen/h). The rows of the picker conditions in Table 14 (effects of varying the picker conditions and the constraints) were aggregated from simulations in 24 fields; neither these records nor the aggregated table is in this repository |
| `adoption_fee.csv` | Table 13, first row: adoption threshold fee φᵃ of each of the 407 field scenarios (yen/h; Experiment 3), the fee of transport robots at which the lowest cost at the automated level equals the lowest cost at the other levels. Designs were selected with two replicates and their costs evaluated with the other five; the fee is interpolated linearly between the fees evaluated (50 to 3,000 yen/h), at the first change of sign. `status`: `found`, `below_50` (automation is not the lowest even at 50 yen/h; counted at the lower end of the ranking) or `none`; `sign_changes`: number of changes of sign; `missing_fees`: number of fees without a value |
| `fig_fee.csv`, `fig_payable.csv` | Table 13: upper limits of the rental fee of transport robots (Experiment 3; the rows under labour shortage are the columns `short_self` and `short_handcart` of `fig_payable.csv`, Experiment 2) |
| `fig_fleet.csv` | Required number of machines by field and design (Experiment 3) |
| `codesign_table_fields.csv` | Fig. 9: cost difference from the lowest manual cost when transport robots are added and when the work system is also reselected (Experiment 3; drawn by `aggregate/fig_codesign.py`). One row per field and fee of transport robots: classification (`cat`), lowest costs of the manual and automated levels in the reselected design (`cost_manual`, `cost_auto`) and lower bound of the cost of the design to which robots are added without other changes (`b_low`); the figure shows the fees of 200 and 300 yen/h |
| `codesign_table.csv` | Numbers of fields in each class of `codesign_table_fields.csv`; the regions of Fig. 9 show these numbers (in the current manuscript the table was replaced by the figure). One row per fee of transport robots (yen/h); columns: `manual`, `both_same_design`, `both_different_design` (Both), `together_only_cost`, `together_only_no_added_design` (Together only), and `added_only_possible`, `not_classified`, `no_feasible_design`; `total` is 407 fields |
| `sim_map_speed_load.csv` | Fig. 10: required number of transport robots by load capacity and travel speed (Experiment 4; line chart drawn by `aggregate/fig_designmap.py`). One row per field (`farm`: training system, width x length in m, row spacing, yield factor, picking rate), harvesting procedure (`way` = `hand`, `mech`), travel speed (`speed`, m/s) and load capacity (`load`, crates); `sim_need` is the required number obtained by simulation (0: the constraints are not satisfied even with eight machines). The figure shows, for `way` = `mech`, the mean of `sim_need` over the six fields; conditions in which a field has `sim_need` = 0 are not drawn |

## Reproducing the figures and tables of the model / 数理モデルの図と表の再現

The figure and table numbers in this file are those of the current manuscript (10 figures, 14 tables and one numbered equation, Eq. (1)); the titles are given as well because the numbers may change. Two kinds of items are distinguished: those obtained from the model or from the aggregated tables in `figures_data/` alone, and those that need the per-run simulation records of Experiment 1. The records are large and are not included in this repository; to obtain them, the simulations of Experiment 1 must be run (`run_validation.py`). Run all commands from the top folder of the repository.

このファイルの図表の番号は、今の原稿（図 10 枚、表 14 枚、番号つきの式は式 (1) の 1 本）の番号です。番号は変わることがあるため、題も併記します。数理モデルだけ、または `figures_data/` の集計済みの表だけから得られる物と、実験 1 の 1 試行ごとのシミュレーションの記録が要る物を分けて示します。記録は容量が大きいため、このリポジトリに含めていません。記録を得るには、実験 1 のシミュレーションを実行する必要があります（`run_validation.py`）。コマンドは、リポジトリの最上位のフォルダで実行します。

### Simulation records of Experiment 1 / 実験 1 のシミュレーションの記録

```bash
uv run python run_validation.py count        # 72 fields, 59,248 conditions per replicate, 3 replicates (177,744 runs); also prints the expected computing time
uv run python run_validation.py try 8        # trial run of one field of the first replicate
uv run python run_validation.py run 8 0 1    # all runs; writes results/validation/<name>.jsonl and skips the parts already written
```

`run <parallel> <machine index> <number of machines>` splits the work over several computers. Each line of a `.jsonl` file is one run (one field, one design, one replicate) in JSON, with the field (`split`, `W`, `H`, `training`, `spacing`, `yield_x`, `rate`), the design (`way`, `crate`, `N`, `R`, `depot`), the conditions (`exp`, `i`, `rep`, `kappa`, `body`, `seed`, `speed`, `mech_s`, `walk`, `u`, `case`) and the results (`ok`, `error`, `makespan_s`, `total_crates`, `total_kg`, `n_self`, `n_self_waited`, `wait_robot_s`, `wait_self_s`, `dwell_max_s`, `max_wait_s`, `depot_wait_s`, `n_depot_waits`). Only fields for which all conditions of the three replicates are present are scored.

`.jsonl` の 1 行が 1 試行（1 圃場・1 設計・1 反復）の JSON で、圃場、設計、条件、結果の欄を持ちます（欄の名前は上の英文と `model/validate.py` の冒頭）。評価するのは、3 回の反復のすべての条件がそろった圃場だけです。

### Worked example of Eq. (1) / 式 (1) の計算例

The times at which crates are placed and arrive at the collection depot, with sufficient and with insufficient machines, are computed with Eq. (1). The figure drawn by the script is not used in the current manuscript. The values are the source of the worked example in the text. Needs the model only (no simulation, no records).

```bash
uv run python figures/fig_balance.py values   # prints the values and compares them with figures_data/Q_balance.csv
uv run python figures/fig_balance.py          # the same, and draws figures/fig_balance_en.pdf and figures/fig_balance_ja.pdf
```

For the field of the example (100 × 100 m hedgerow, 8 pickers, crates placed in the row, load capacity of 2 crates) the script gives 650 crates, a = 1,039 s, b = 305 s, T_h = 23.5 h, and a completion time of 23.7 h with three machines and 55.1 h with one. The times at the centres of the 96 intervals agree with `figures_data/Q_balance.csv` to the four decimals stored there; the completion time also includes the last crate (c = 1).

機械が十分な場合と不足する場合の、箱が置かれる時刻と集荷拠点に着く時刻を、式 (1) で計算します。台本が描く図は、今の原稿の図には使っていません。値は、本文の計算例の値の元です。数理モデルだけで再現できます（シミュレーションも記録も不要）。計算例の圃場（100 × 100 m の垣根仕立て、8 人、箱を畝に置く手順、積載量 2 箱）で、箱の数 650、a = 1,039 s、b = 305 s、T_h = 23.5 h、完了時間は 3 台で 23.7 h、1 台で 55.1 h です。96 区間の中央の時刻は、`figures_data/Q_balance.csv` の値（小数 4 桁）と一致します。完了時間には、最後の箱（c = 1）も含めます。

### Fig. 7 "Relation between the human–machine load ratio ρ and the completion time" / 図 7「人と機械の負荷比 ρ と完了時間の関係」

Needs the aggregated table `figures_data/V_rho.csv` only (no simulation, no records).

```bash
uv run python figures/fig_rho.py values   # prints the values
uv run python figures/fig_rho.py          # the same, and draws figures/fig_rho_en.pdf and figures/fig_rho_ja.pdf
```

`figures_data/V_rho.csv` has one row for each of the 22,885 conditions of the procedure in which crates are placed in the row in the 72 validation fields (means of three replicates): the condition, the load ratio `rho` obtained with the model, the simulated completion time divided by T_h (`y`), and the errors in percent of the approximation max{1, ρ} T_h (`e_approx`) and of the model (`e_model`). The script prints the share of conditions with an error within 10%: 92.8% for the approximation and 99.0% for the model, and 84.3% and 99.9% in the 1,899 conditions with ρ from 0.9 to less than 1.1. The table is aggregated from the `time.csv` written by `model/validate.py score` (records needed): the rows with `way` = `mech` are averaged over the three replicates, `rho` is the column `mTm` divided by `mTh`, and the model value is the column `mT`. The script that does this aggregation is not in this repository.

集計済みの表 `figures_data/V_rho.csv` だけで再現できます（シミュレーションも記録も不要）。検証用の 72 圃場の、箱を畝に置く手順の 22,885 条件（3 回の反復の平均）ごとに、条件、数理モデルで求めた負荷比（`rho`）、シミュレーションの完了時間を T_h で割った値（`y`）、近似 max{1, ρ} T_h の誤差（`e_approx`、%）、数理モデルの誤差（`e_model`、%）を持ちます。台本は、誤差が 10% 以内の条件の割合（近似 92.8%、数理モデル 99.0%。ρ が 0.9 以上 1.1 未満の 1,899 条件では 84.3% と 99.9%）を表示します。この表は、`model/validate.py score` が書く `time.csv`（記録が要ります）から集計した値です（`way` が `mech` の行を 3 回の反復で平均し、`rho` は列 `mTm` ÷ `mTh`、数理モデルの値は列 `mT`）。この集計を行う台本は、このリポジトリに含まれていません。

### Table 8 "Accuracy of the predictions of the mathematical model against the simulation" / 表 8「シミュレーションに対する数理モデルの予測の精度」

Needs the records of Experiment 1.

```bash
uv run python model/validate.py selftest                        # scoring rules checked against values worked out by hand (no records needed)
uv run python model/validate.py model out/                      # model side only (no records needed; about 10 minutes on one core)
uv run python model/validate.py score results/validation out/   # model against the records
```

`score` prints a summary (labels in Japanese) and writes four files in `out/`: `time.csv` (completion time of the model divided by that of the simulation, minus 1, for every run), `need.csv` (required number of the simulation and of the model for every set of designs that differ only in the number of machines, and the difference in levels), `choice.csv` (design selected with the model and with the simulation for every field and fee) and `fee.csv` (break-even rental fee of the model and of the simulation for every field). The rows of the table are the share of runs with an error in the completion time within 10% (98.6% of 177,744 runs in the paper); for the required number, over the 6,383 sets with three or more levels evaluated, the share at the same level (68.5%), the share within one machine (90.4% of the 5,320 sets in which both have a required number), the share in which the existence of a required number agrees (94.7%) and the share in which the constraints are met in the simulation with the number given by the model (90.0% of 5,466 sets); and the shares of fields whose break-even rental fee differs by 50 yen/h or less and by 100 yen/h or less (69.4% and 97.2% of 72 fields). When the model gives a number between two levels evaluated, the next higher level is used. In the count of levels (`st` in `need.csv`), "no required number" is counted as one level above the highest level evaluated; the counts in machines (`machine_error` in `model/validate.py`) leave such sets out and give the agreement on the existence separately. `model` writes the model side alone (`need_model.csv`, `choice_model.csv`, `fee_model.csv`).

実験 1 の記録が要ります。`score` は、まとめ（日本語の見出し）を表示し、`out/` に `time.csv`（試行ごとの、数理モデルの完了時間 ÷ シミュレーションの完了時間 − 1）、`need.csv`（台数だけが異なる設計の組ごとの、シミュレーションと数理モデルの必要台数と水準の差）、`choice.csv`（圃場と料金ごとに選んだ設計）、`fee.csv`（圃場ごとの損益分岐料金）を書きます。表の行は、完了時間の誤差が 10% 以内の試行の割合（論文では 177,744 試行の 98.6%）、必要台数については、評価した水準が 3 つ以上の 6,383 組で、同じ水準の割合（68.5%）、差が 1 台以内の割合（両方に必要台数が在る 5,320 組の 90.4%）、必要台数の有無が一致する割合（94.7%）、数理モデルの台数がシミュレーションで制約を満たす割合（5,466 組の 90.0%）、損益分岐料金の差が 50 円/h 以内・100 円/h 以内の圃場の割合（72 圃場の 69.4%・97.2%）です。数理モデルの台数が、評価した水準の間に在る場合は、すぐ上の水準に直します。水準の差（`need.csv` の `st`）では、「必要台数が無い」を、評価した最も上の水準の 1 つ上と数えます。台数で数える値（`model/validate.py` の `machine_error`）では、その組を除き、有無の一致を別に数えます。記録が無くても、`selftest` と `model`（数理モデルの側の値だけ。1 コアで約 10 分）は実行できます。

The range of applicability of the model in this repository is the condition stated in the paper (the number of pickers does not exceed the number of rows harvested; `inside` in `model/model.py`). The values of Table 8 are those of all runs, without restricting them to this range.

このリポジトリの数理モデルの適用範囲は、論文の条件（作業者の人数が、収穫する畝の数以下。`model/model.py` の `inside`）です。表 8 の値は、適用範囲で絞らない、すべての試行の値です。

#### Notes on the validation / 検証についての注記

Three points should be kept in mind when the values of Table 8 are read.

(a) Number of crates. The accuracy of the completion time is computed with the total number of crates taken from the amount harvested in the simulation records (`C` = `total_kg` divided by the crate capacity, in `times` of `model/validate.py`). With the total number of crates of the equation of the paper, C = ⌊W/s⌋ s L y/q, the share of runs with an error within 10% changes from 98.6% to 97.9% (177,744 runs). The number of crates of the records divided by that of the equation has a median of 0.992 and ranges from 0.969 to 0.997. `aggregate/crate_count_check.py <out>/time.csv` prints these values (records needed).

(b) Correction of the completion time on the simulation side. In the selection of designs and in the break-even rental fee, the cost on the simulation side uses, for designs with eight or fewer pickers, the completion time corrected by the mean picking rate of the pickers drawn in that replicate (`fair_hours` in `pick6.py`); the accuracy of the completion time in (a) does not use this correction. Without the correction, the mean increase in cost of the designs selected with the model changes from 0.52% to 1.13%, and the shares of fields whose break-even rental fee differs by 50 yen/h or less and by 100 yen/h or less are 62.5% instead of 69.4% and 97.2% in both cases. The values of the break-even rental fee are printed by `aggregate/review2.py light` from `figures_data/validation_fee.csv` (no records needed), and those of the selection of designs by `aggregate/review2.py heavy <records>` (records needed).

(c) Correction after the evaluation. The equations and the scoring were fixed before the validation results were obtained. After the evaluation, an error was found in `haul` of `model/machine.py`: the calculation ended at the centre of the last of the 96 intervals and left out the last crate (c = 1), so that T was earlier than T_h in 17% of the runs of the procedure in which crates are placed in the row. The last crate was added (`tests/test_model_last_crate.py`), and all values in this repository were recalculated from the same records; the structure of the equations and the scoring were not changed. In Table 8, the share of runs with an error within 10% changed from 98.7% to 98.6%, and the share of fields whose break-even rental fee differs by 50 yen/h or less from 79.2% to 69.4%.

表 8 の値を読む際に、次の 3 点に注意が必要です。

(a) 箱の総数。完了時間の精度は、箱の総数に、シミュレーションの記録の収穫量から求めた値を用いて計算しています（`model/validate.py` の `times` の `C` ＝ `total_kg` ÷ 箱の容量）。論文の式の箱の総数 C ＝ ⌊W/s⌋ s L y/q を用いると、誤差が 10% 以内の試行の割合は、98.6% から 97.9% に変わります（177,744 試行）。記録の箱の数を式の箱の数で割った値は、中央値が 0.992、範囲が 0.969〜0.997 です。`aggregate/crate_count_check.py <出力>/time.csv` が、これらの値を表示します（記録が要ります）。

(b) シミュレーションの側の完了時間の補正。設計の選択と損益分岐料金では、シミュレーションの側の費用に、作業者が 8 人以下の設計について、その反復で抽出された作業者の収穫速度の平均で補正した完了時間を用いています（`pick6.py` の `fair_hours`）。(a) の完了時間の精度には、この補正を用いていません。補正を用いない場合、数理モデルで選んだ設計の費用の増加の平均は 0.52% から 1.13% に変わり、損益分岐料金の差が 50 円/h 以内・100 円/h 以内の圃場の割合は、69.4% が 62.5% になり、100 円/h 以内は 97.2% のままです。損益分岐料金の値は `aggregate/review2.py light` が `figures_data/validation_fee.csv` から表示し（記録は不要）、設計の選択の値は `aggregate/review2.py heavy <記録>` が表示します（記録が要ります）。

(c) 評価の後の修正。式と採点の方法は、検証の結果を得る前に固定しました。評価の後に、`model/machine.py` の `haul` に誤りが見つかりました。計算が 96 区間の最後の区間の中央で終わり、最後の箱（c = 1）が抜けていたため、箱を畝に置く手順の試行の 17% で、T が T_h より早くなっていました。最後の箱を加え（`tests/test_model_last_crate.py`）、同じ記録から、このリポジトリの値をすべて計算し直しました。式の構成と採点の方法は変えていません。表 8 では、完了時間の誤差が 10% 以内の試行の割合が 98.7% から 98.6% に、損益分岐料金の差が 50 円/h 以内の圃場の割合が 79.2% から 69.4% に変わりました。

### Difference in the break-even rental fee (Table 8) / 損益分岐料金の差（表 8）

The table `figures_data/validation_fee.csv` holds, for each of the 72 validation fields, the break-even rental fee of the model (`式`) and of the simulation (`記録`); it is the `fee.csv` written by `model/validate.py score` (records needed) with one more column, the value of the simulation without the correction of (b) above. `figures_data/P_feediff.csv` holds the distribution of the difference (model minus simulation): for each interval of 12.5 yen/h (`lo`, `hi`), the number of fields (`fields`) and their share in percent (`share_pct`) among the 72 fields (`n`). The intervals within ±50 yen/h contain 50 fields (69.4%) and those within ±100 yen/h contain 70 fields (97.2%). `aggregate/fig_feediff.py` makes this distribution from `validation_fee.csv` (no records needed); the figure it draws is not used in the current manuscript.

`figures_data/validation_fee.csv` は、検証用の 72 圃場ごとの、数理モデルの損益分岐料金（`式`）とシミュレーションの損益分岐料金（`記録`）の表です。`model/validate.py score` が書く `fee.csv`（記録が要ります）に、上の (b) の補正を用いないシミュレーションの値の列を 1 つ加えた物です。`figures_data/P_feediff.csv` は、差（数理モデル − シミュレーション）の度数分布で、12.5 円/h の区間（`lo`・`hi`）ごとに、72 圃場（`n`）のうちの圃場の数（`fields`）と割合（`share_pct`、%）を持ち、±50 円/h 以内に 50 圃場（69.4%）、±100 円/h 以内に 70 圃場（97.2%）が入ります。`aggregate/fig_feediff.py` が、`validation_fee.csv` からこの度数分布を作ります（記録は不要）。この台本が描く図は、今の原稿の図には使っていません。

### Table 9 "Share of predictions by the proposed model and three equations that agree with the simulation" / 表 9「提案するモデルと 3 つの式の予測が、シミュレーションと一致する割合」

The aggregated table `figures_data/tab_baseline.csv` holds the values of the table as fractions: for each equation and harvesting procedure, the number of sets, the shares of sets whose required number is at the same level, at the same or an adjacent level, lower by two levels or more, lower and higher than in the simulation; the number of sets in which both have a required number (`sets_with_both`), the mean absolute error in machines and the share within one machine in these sets (`mean_abs_error`, `within_1_machine`), the share in which the existence of a required number agrees (`feasibility_agrees`), and the share of the sets with a number given by the equation (`sets_with_model`) in which that number meets the constraints in the simulation (`constraints_met`); and the share of runs with an error in the completion time within 10%. For example, the proposed model is at the same or an adjacent level in 96.9% of the 3,192 sets of the procedure in which crates are handed to a machine and in 97.1% of the 3,191 sets of the procedure in which crates are placed in the row, against 40.0% and 75.1% for the capacity calculation.

- Rows of the proposed model: `need.csv` and `time.csv` written by `model/validate.py score` (records needed), counted for each harvesting procedure (`way` = `hand`, `mech`).
- Rows of the capacity calculation, the finite-source queue and the conference-paper equation: `model/baseline_compare.py` computes these equations from the same input values as the model and scores them against the records with the scoring functions of `model/validate.py` (records needed). The equations are written out at the head of the script.
```bash
uv run python model/validate.py score results/validation out/               # first: need.csv and time.csv of the proposed model
uv run python model/baseline_compare.py results/validation out/ out_base/   # writes out_base/tab_baseline.csv in the format of figures_data/tab_baseline.csv (without the four rows of the simplified model)
```

- Rows "Proposed model, distance averaged" and "Proposed model, no distance between crates": the proposed model with one quantity simplified, an analysis added after the validation results had been obtained. In the first, the distance from each crate to the collection depot is replaced by its mean over all crates; the script for this case is not in this repository. In the second, the distance between crates g is set to 0 (`model/drop_gap.py`, below). Everything else, including the scoring, is unchanged, and nothing was fitted again.
- Rows "between replicates": agreement of the required number between two replicates of the simulation on the 72 development fields (same level in 83.3% of the pairs for the procedure in which crates are handed to a machine and 89.3% for the procedure in which crates are placed in the row; same or adjacent level in 99.4% for both). These values were aggregated from the per-run records of the development fields. Neither these records nor the scripts that produce and aggregate them are in this repository, and the values are not in the csv file.

集計済みの表 `figures_data/tab_baseline.csv` が、表の値（割合は小数）です。提案するモデルの行は、`model/validate.py score` が書く `need.csv`・`time.csv` を、収穫の手順（`way` が `hand`・`mech`）ごとに数えた値です（記録が要ります）。単純な容量の計算、有限の客の待ち行列、会議論文の式の行は、`model/baseline_compare.py` が、数理モデルと同じ入力の値からこれらの式を計算し、`model/validate.py` の採点の関数で記録と比べて出します（記録が要ります。式は台本の冒頭に記しています）。`model/validate.py score` を先に実行し、その出力のフォルダを渡すと、`figures_data/tab_baseline.csv` と同じ形の `tab_baseline.csv` を書きます（次の 4 行は含みません）。「Proposed model, distance averaged」と「Proposed model, no distance between crates」の 4 行は、数理モデルの 1 つの量を簡単にした場合の値で、検証の結果を得た後に加えた分析です。前者は、箱ごとの集荷拠点までの距離を、全部の箱の平均に置き換えた場合です（この計算の台本は、このリポジトリに含まれていません）。後者は、箱の間の距離 g を 0 とした場合です（下の `model/drop_gap.py`）。ほかの式と採点の方法は変えず、係数の合わせ直しもしていません。「反復の間」の 2 行（検討用の 72 圃場で、2 つの反復の必要台数が同じ水準であった組は、機械に箱を渡す手順で 83.3%、箱を畝に置く手順で 89.3%、同じか隣の水準であった組は、どちらも 99.4%）は、検討用の圃場の 1 試行ごとの記録から集計した値です。その記録も、記録を作る台本・集計する台本も、このリポジトリに含まれておらず、csv にも入っていません。

#### Model without the distance between crates / 箱の間の距離を除いたモデル

The text that accompanies Table 9 gives the accuracy of the model when the distance between crates, g, is removed. This analysis was added after the validation results had been obtained. `model/drop_gap.py` sets g (`gap` in `model/machine.py`) to 0, leaves the other expressions, the input values and the scoring unchanged, and recalculates the completion time and the required number (records needed; about 10 minutes with 8 processes). It stops if the full model does not reproduce `time.csv` and `need.csv`. The margin along the rows that `dwell` in `model/model.py` adds when the crate dwell time is compared with its upper limit is not part of `gap` and remains.

```bash
uv run python model/validate.py score results/validation out/   # first
uv run python model/drop_gap.py out/ 8                           # writes out/drop_gap.csv, the same as figures_data/drop_gap.csv
```

Without g, the share of sets with the same required number falls from 67.3% to 41.9% when crates are handed to a machine. When crates are placed in the row, the share of completion times with an error within 10% falls from 98.5% to 52.8%, the share of sets with the same required number rises from 69.7% to 81.7%, and the share in which the number given by the model satisfies the constraints falls from 98.0% to 94.1%.

表 9 に続く本文の、箱の間の距離 g を除いた場合の値です。検証の結果を得た後に加えた分析です。`model/drop_gap.py` は、g（`model/machine.py` の `gap`）を 0 に置き換え、ほかの式、入力の値、採点の方法は変えずに、完了時間と必要台数を計算し直します（記録が要ります。8 並列で約 10 分）。元のモデルの値が `time.csv`・`need.csv` と一致しなければ止まります。箱の滞留時間を上限と比べる時に `model/model.py` の `dwell` が加える、畝に沿う方向の余裕は、`gap` に含まれないため残ります。g を除くと、機械に箱を渡す手順では、必要台数が同じ組の割合が 67.3% から 41.9% に下がります。箱を畝に置く手順では、完了時間の誤差が 10% 以内の割合が 98.5% から 52.8% に下がり、必要台数が同じ組の割合は 69.7% から 81.7% に上がり、モデルの台数で制約を満たす組の割合は 98.0% から 94.1% に下がります。

### Required number of machines / 必要台数

The model is used to narrow the candidates for the required number to the level obtained and the levels adjacent to it, and the number is settled by evaluating these candidates in the simulation.

1. Compute the required number with the model (`need` in `model/model.py`; for the designs of Experiment 1, `uv run python model/validate.py model out/` writes `out/need_model.csv`).
2. Keep the level given by the model and the levels adjacent to it as candidates (`uv run python model/screen.py candidates out/need_model.csv out/candidates.csv`; no records needed).
3. Evaluate the candidates in the simulation with several replicates, starting from the level given by the model: if it satisfies the constraints go down one level at a time, otherwise go up, and stop where a level that satisfies the constraints lies just above one that does not (`settle` in `model/screen.py`). `uv run python model/screen.py count out/need.csv` counts, from the `need.csv` written by `model/validate.py score` (records needed), how often the candidates contain the required number of the simulation and how many levels the procedure evaluates. `uv run python model/screen.py selftest` checks the procedure against examples worked out by hand.

必要台数は、数理モデルで候補を、求めた水準とその前後 1 水準に絞り、その候補をシミュレーションで評価して確定します。(1) 数理モデルで必要台数を求めます（`model/model.py` の `need`）。(2) 求めた水準とその前後 1 水準を候補にします（`model/screen.py candidates`）。(3) 数理モデルの水準から始めて、制約を満たせば 1 水準ずつ下へ、満たさなければ上へ進み、満たす水準のすぐ下が満たさない所で止めます（`model/screen.py` の `settle`）。シミュレーションは複数回の反復で評価します。

### Equations and their implementation / 式と実装の対応

`model/EQUATIONS.md` lists the numbered equation of the paper (Eq. (1), the arrival time of a crate at the collection depot), the quantities given in the text without a number (completion time, load ratio, maximum crate dwell time, required number of machines, break-even rental fee) and the steps of the calculation described in the text, with the file and function that implement each. The comments in the code use the equation numbers of an earlier version of the manuscript; `model/EQUATIONS.md` gives the correspondence.

論文の番号つきの式（式 (1)。箱が集荷拠点に着く時刻）、本文に番号なしで示した量（完了時間、負荷比、箱の滞留時間の最大値、必要台数、損益分岐料金）、本文の計算の手順が、どのファイルのどの関数に在るかは、`model/EQUATIONS.md` にまとめています。コードのコメントは、前の版の原稿の式の番号を用いており、その対応も `model/EQUATIONS.md` に示します。

### Version used in the paper / 論文に対応する版

Version used in the paper: tag `____` (to be set at release).

論文に対応する版: タグ `____`（公開の時に記入）。

### Verification of the simulator / シミュレーターの検証

`VERIFICATION.md` lists the conditions for which the result is known without the simulator, with the tests and the counts over the runs of Experiment 1.

`VERIFICATION.md` は、シミュレーターを使わずに結果が分かる条件と、対応するテスト、実験 1 の試行で数えた結果の一覧です。

## Scope / 使える範囲

The work flow is not specific to grapes: where people pick by hand along rows, fill crates and carry them to a collection point, the picking rate, crate, yield and field dimensions can be replaced by those of the crop. The results in the paper were obtained for vineyards and must be recomputed for other crops. Not every work practice can be represented. Weather, machine breakdown, charging, breaks and fatigue are not modelled.

作業の流れは葡萄に固有ではなく、値を置き換えれば、畝に沿って手で収穫し箱で運ぶ作物に使えます。すべての現場の作業を表せるわけではありません。

## Relation to earlier work

The simulator extends the one developed for the authors' earlier conference paper.
