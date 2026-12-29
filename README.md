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
| `model/fitted.py` | Earlier version of the model with four fitted coefficients. `model/model.py` uses its field geometry, constants and the dwell-time estimates of the means of transport other than crates placed in the row |
| `figures/fig_balance.py` | Draws the figure of the times at which crates are placed and arrive at the collection depot, from the model alone |
| `figures/fig_rho.py` | Draws the figure of the relation between the load ratio and the completion time, from `figures_data/V_rho.csv` |
| `archive/` | Check of the earlier version of the model (`score.py`, `score_lease.py`, and the selected designs and checksums recorded at that time). It is not used in the paper |
| `run_final_a.py`, `run_final_extra.py` | Simulation runs of Experiment 2 (`compare`, `system`) and Experiment 4 (`machine`), and the runs without congestion from which the candidate designs of Experiment 3 are taken (`compare`, `fine`) |
| `run_final_b.py`, `pick6.py`, `choose_k.py` | Experiment 3: selection and evaluation of designs with congestion. The main cost form rents the machines for the harvest season and treats the hand cart as already owned (0 yen); the purchase prices in `pick6.py` belong to the earlier purchase form, kept for reproducibility |
| `run_final_redo.py` | Re-runs, with the same conditions and seeds, of the trials whose results could change after corrections to the simulator |
| `run_cea*.py` | Settings shared by the experiments above |
| `figures_data/` | Data behind the figures and tables of the paper (see the list below) |
| `tests/` | Tests of the simulator and the control screen. Tests of parts that are not in this repository are skipped (`tests/conftest.py`) |

`archive/` holds the check of the earlier version of the model. The checksums in `archive/fixed.json` and `archive/fixed_lease.json` are those of the files as they were when the check was recorded (then named `model/model.py` and `model/score.py`); the comments and import lines of these files have since been edited, so the checksums no longer match the current files.

`model/` には論文の数理モデルを置いています（入口は `model/model.py`。式と関数の対応は `model/EQUATIONS.md`）。`archive/` は、前の版の式の確認で、論文では使っていません。`archive/fixed.json`・`archive/fixed_lease.json` の sha256 は、記録した時点のファイル（`model/model.py`・`model/score.py` という名前であった物）の値で、コメントと import の行を直した今のファイルとは一致しません。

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

`figures_data/` holds the values behind the figures and tables of the paper. Except for the items under "Reproducing the figures and tables of the model" below, the scripts that aggregate the simulation records into these files and draw the figures are not in this repository yet.

論文の実験は 4 つです。このリポジトリの台本で、実験 1〜4 のシミュレーションを実行できます（実験 1 は `run_validation.py` で検証用の 72 圃場。検討用の 72 圃場の台本は含まれていません。実験 2〜4 は `run_final_a.py` ほか）。`figures_data/` には、論文の図表の元になった値を置いています。下の「数理モデルの図と表の再現」に挙げる物を除き、シミュレーションの記録からこれらの値を集計する台本と、図を描く台本は、まだ含まれていません。

| File in `figures_data/` | Figure or table in the paper |
|---|---|
| `Q_balance.csv` | Figure: times at which crates are placed and arrive at the collection depot (values of the mathematical model; recomputed by `figures/fig_balance.py`) |
| `R_sim.csv` | Figure: snapshots of the simulation (the selected times and the progress of the harvest) |
| `tab_baseline.csv` | Tables: accuracy of the required number, and comparison of the predictions of the required number and the completion time with the capacity calculation, the finite-source queue and the conference-paper equation (Experiment 1; shares as fractions) |
| `P_feediff.csv` | Text and table: shares of fields in which the break-even rental fee of the mathematical model is within 50 and 100 yen/h of that of the simulation (Experiment 1; distribution of the difference) |
| `V_rho.csv` | Figure: relation between the load ratio and the completion time, and prediction error (Experiment 1, procedure in which crates are placed in the row; drawn by `figures/fig_rho.py`) |
| `fig_intime.csv` | Shortest completion time by field, number of people and means of transport (Experiment 2), from which the next three files are computed |
| `unloader_a_table7.csv` | Table: change in completion time relative to self-transport |
| `O_timechange_panels.csv` | Figure: change in completion time relative to self-transport |
| `M_intime.csv` | Text: conditions under which the harvest is completed within the deadline |
| `handling_split.csv` | Table and figure: decomposition of the effect of automating loading and unloading (Experiment 1) |
| `fig_cover.csv`, `fig_payable.csv` | Table: labour shortage coverable by transport robots, and upper limit of the fee payable when the number of people is insufficient (Experiment 2) |
| `tab_guide.csv` | Table: numbers of pickers and machines in the lowest-cost automated designs (Experiment 3). Columns: block size; fields in which automation gives the lowest cost at fees of 50, 100, 200 and 300 yen/h (count/total and share); break-even rental fee (median, quartiles in parentheses, n); pickers/machines at picking rates of 1.5, 3.5 and 8.5 crates/h (n) |
| `N_autoshare_a.csv`, `N_autoshare_b.csv`, `fig_stage.csv` | Figure and text: share of fields in which automation gives the lowest cost, and distribution of the break-even rental fee (Experiment 3) |
| `fig_fee.csv`, `fig_payable.csv` | Table: upper limits of the rental fee of transport robots (Experiment 3) |
| `fig_fleet.csv` | Required number of machines by field and design (Experiment 3) |
| `codesign_table.csv` | Table: classification of fields by the decision on introduction (Experiment 3). One row per fee of transport robots (yen/h); columns: `manual`, `both_same_design`, `both_different_design` (Both), `together_only_cost`, `together_only_no_added_design` (Together only), and `added_only_possible`, `not_classified`, `no_feasible_design`, whose sum is the last column of the table; `total` is 407 fields |
| `sim_map_speed_load.csv` | Figure: required number of transport robots for each travel speed and load capacity (Experiment 4). One row per field (`farm`: training system, width x length in m, row spacing, yield factor, picking rate), harvesting procedure (`way` = `hand`, `mech`), travel speed (`speed`, m/s) and load capacity (`load`, crates); `sim_need` is the required number obtained by simulation (0: the constraints are not satisfied even with eight machines). The figure shows the sum of `sim_need` over the six fields |

## Reproducing the figures and tables of the model / 数理モデルの図と表の再現

The figure and table numbers below are those of the current manuscript; the titles are given as well because the numbers may change. Two kinds of items are distinguished: those obtained from the model or from the aggregated tables in `figures_data/` alone, and those that need the per-run simulation records of Experiment 1. The records are large and are not included in this repository; to obtain them, the simulations of Experiment 1 must be run (`run_validation.py`). Run all commands from the top folder of the repository.

下の図表の番号は、今の原稿の番号です。番号は変わることがあるため、題も併記します。数理モデルだけ、または `figures_data/` の集計済みの表だけから得られる物と、実験 1 の 1 試行ごとのシミュレーションの記録が要る物を分けて示します。記録は容量が大きいため、このリポジトリに含めていません。記録を得るには、実験 1 のシミュレーションを実行する必要があります（`run_validation.py`）。コマンドは、リポジトリの最上位のフォルダで実行します。

### Simulation records of Experiment 1 / 実験 1 のシミュレーションの記録

```bash
uv run python run_validation.py count        # 72 fields, 59,248 conditions per replicate, 3 replicates (177,744 runs); also prints the expected computing time
uv run python run_validation.py try 8        # trial run of one field of the first replicate
uv run python run_validation.py run 8 0 1    # all runs; writes results/validation/<name>.jsonl and skips the parts already written
```

`run <parallel> <machine index> <number of machines>` splits the work over several computers. Each line of a `.jsonl` file is one run (one field, one design, one replicate) in JSON, with the field (`split`, `W`, `H`, `training`, `spacing`, `yield_x`, `rate`), the design (`way`, `crate`, `N`, `R`, `depot`), the conditions (`exp`, `i`, `rep`, `kappa`, `body`, `seed`, `speed`, `mech_s`, `walk`, `u`, `case`) and the results (`ok`, `error`, `makespan_s`, `total_crates`, `total_kg`, `n_self`, `n_self_waited`, `wait_robot_s`, `wait_self_s`, `dwell_max_s`, `max_wait_s`, `depot_wait_s`, `n_depot_waits`). Only fields for which all conditions of the three replicates are present are scored.

`.jsonl` の 1 行が 1 試行（1 圃場・1 設計・1 反復）の JSON で、圃場、設計、条件、結果の欄を持ちます（欄の名前は上の英文と `model/validate.py` の冒頭）。評価するのは、3 回の反復のすべての条件がそろった圃場だけです。

### Fig. 7 "Times at which crates are placed and arrive at the collection depot" / 図 7「箱が置かれる時刻と集荷拠点に着く時刻」

Needs the model only (no simulation, no records).

```bash
uv run python figures/fig_balance.py values   # prints the values and compares them with figures_data/Q_balance.csv
uv run python figures/fig_balance.py          # the same, and draws figures/fig_balance_en.pdf and figures/fig_balance_ja.pdf
```

For the field of the figure (100 × 100 m hedgerow, 8 pickers, crates placed in the row, load capacity of 2 crates) the script gives 650 crates, a = 1,039 s, b = 305 s, T_h = 23.5 h, and a completion time of 23.6 h with three machines and 55.1 h with one. The values agree with `figures_data/Q_balance.csv` to the four decimals stored there.

数理モデルだけで再現できます（シミュレーションも記録も不要）。図の圃場（100 × 100 m の垣根仕立て、8 人、箱を畝に置く手順、積載量 2 箱）で、箱の数 650、a = 1,039 s、b = 305 s、T_h = 23.5 h、完了時間は 3 台で 23.6 h、1 台で 55.1 h となり、`figures_data/Q_balance.csv` の値（小数 4 桁）と一致します。

### Fig. 9 "Relation between the load ratio and the completion time" / 図 9「負荷の比と完了時間の関係」

Needs the aggregated table `figures_data/V_rho.csv` only (no simulation, no records).

```bash
uv run python figures/fig_rho.py values   # prints the values
uv run python figures/fig_rho.py          # the same, and draws figures/fig_rho_en.pdf and figures/fig_rho_ja.pdf
```

`figures_data/V_rho.csv` has one row for each of the 22,885 conditions of the procedure in which crates are placed in the row in the 72 validation fields (means of three replicates): the condition, the load ratio `rho` obtained with the model, the simulated completion time divided by T_h (`y`), and the errors in percent of the approximation max{1, ρ} T_h (`e_approx`) and of the model (`e_model`). The script prints the share of conditions with an error within 10%: 92.8% for the approximation and 99.0% for the model, and 84.3% and 99.9% in the 1,899 conditions with ρ from 0.9 to less than 1.1. The script that aggregates the per-run records of Experiment 1 into this table is not in this repository.

集計済みの表 `figures_data/V_rho.csv` だけで再現できます（シミュレーションも記録も不要）。検証用の 72 圃場の、箱を畝に置く手順の 22,885 条件（3 回の反復の平均）ごとに、条件、数理モデルで求めた負荷の比（`rho`）、シミュレーションの完了時間を T_h で割った値（`y`）、近似 max{1, ρ} T_h の誤差（`e_approx`、%）、数理モデルの誤差（`e_model`、%）を持ちます。台本は、誤差が 10% 以内の条件の割合（近似 92.8%、数理モデル 99.0%。ρ が 0.9 以上 1.1 未満の 1,899 条件では 84.3% と 99.9%）を表示します。実験 1 の 1 試行ごとの記録からこの表を集計する台本は、このリポジトリに含まれていません。

### Table 7 "Accuracy of the predictions of the mathematical model" / 表 7「数理モデルの予測の精度」

Needs the records of Experiment 1.

```bash
uv run python model/validate.py selftest                        # scoring rules checked against values worked out by hand (no records needed)
uv run python model/validate.py model out/                      # model side only (no records needed; about 10 minutes on one core)
uv run python model/validate.py score results/validation out/   # model against the records
```

`score` prints a summary (labels in Japanese) and writes four files in `out/`: `time.csv` (completion time of the model divided by that of the simulation, minus 1, for every run), `need.csv` (required number of the simulation and of the model for every set of designs that differ only in the number of machines, and the difference in levels), `choice.csv` (design selected with the model and with the simulation for every field and fee) and `fee.csv` (break-even rental fee of the model and of the simulation for every field). The rows of the table are the share of runs with an error in the completion time within 10% (98.7% of 177,744 runs in the paper), the shares of sets whose required number is at the same level and at the same or an adjacent level (68.4% and 97.0% of 6,383 sets), and the shares of fields whose break-even rental fee differs by 50 yen/h or less and by 100 yen/h or less (79.2% and 97.2% of 72 fields). `model` writes the model side alone (`need_model.csv`, `choice_model.csv`, `fee_model.csv`).

実験 1 の記録が要ります。`score` は、まとめ（日本語の見出し）を表示し、`out/` に `time.csv`（試行ごとの、数理モデルの完了時間 ÷ シミュレーションの完了時間 − 1）、`need.csv`（台数だけが異なる設計の組ごとの、シミュレーションと数理モデルの必要台数と水準の差）、`choice.csv`（圃場と料金ごとに選んだ設計）、`fee.csv`（圃場ごとの損益分岐料金）を書きます。表の行は、完了時間の誤差が 10% 以内の試行の割合（論文では 177,744 試行の 98.7%）、必要台数が同じ水準・同じか隣の水準の組の割合（6,383 組の 68.4%・97.0%）、損益分岐料金の差が 50 円/h 以内・100 円/h 以内の圃場の割合（72 圃場の 79.2%・97.2%）です。記録が無くても、`selftest` と `model`（数理モデルの側の値だけ。1 コアで約 10 分）は実行できます。

The range of applicability of the model in this repository is the condition stated in the paper (the number of pickers does not exceed the number of rows harvested; `inside` in `model/model.py`). The values of Table 7 are those of all runs, without restricting them to this range.

このリポジトリの数理モデルの適用範囲は、論文の条件（作業者の人数が、収穫する畝の数以下。`model/model.py` の `inside`）です。表 7 の値は、適用範囲で絞らない、すべての試行の値です。

### Difference in the break-even rental fee (text and Table 7) / 損益分岐料金の差（本文と表 7）

The aggregated table `figures_data/P_feediff.csv` holds the distribution behind the values of the difference in the break-even rental fee between the model and the simulation given in the text and in Table 7: for each interval of 12.5 yen/h (`lo`, `hi`), the number of fields (`fields`) and their share in percent (`share_pct`) among the 72 validation fields (`n`). The intervals within ±50 yen/h contain 57 fields (79.2%) and those within ±100 yen/h contain 70 fields (97.2%). The value for each field is the column of the model minus that of the simulation in `fee.csv`, written by `model/validate.py score` (records needed). A script that makes this distribution from `fee.csv` is not in this repository.

集計済みの表 `figures_data/P_feediff.csv` が、本文と表 7 の、損益分岐料金の数理モデルとシミュレーションの差の値の元になる度数分布です。12.5 円/h の区間（`lo`・`hi`）ごとに、検証用の 72 圃場（`n`）のうちの圃場の数（`fields`）と割合（`share_pct`、%）を持ち、±50 円/h 以内に 57 圃場（79.2%）、±100 円/h 以内に 70 圃場（97.2%）が入ります。圃場ごとの値は、`model/validate.py score` が書く `fee.csv` の、数理モデルの列からシミュレーションの列を引いた値です（記録が要ります）。`fee.csv` から度数分布を作る台本は、このリポジトリに含まれていません。

### Table 8 "Comparison of the predictions of the required number and the completion time" / 表 8「必要台数と完了時間の予測の比較」

The aggregated table `figures_data/tab_baseline.csv` holds the values of the table as fractions: for each equation and harvesting procedure, the number of sets, the shares of sets whose required number is at the same level, at the same or an adjacent level, lower by two levels or more, lower and higher than in the simulation, and the share of runs with an error in the completion time within 10%. For example, the proposed model is at the same or an adjacent level in 96.9% of the 3,192 sets of the procedure in which crates are handed to a machine and in 97.1% of the 3,191 sets of the procedure in which crates are placed in the row, against 40.0% and 75.1% for the capacity calculation.

- Rows of the proposed model: `need.csv` and `time.csv` written by `model/validate.py score` (records needed), counted for each harvesting procedure (`way` = `hand`, `mech`).
- Rows of the capacity calculation, the finite-source queue and the conference-paper equation: the script that computes these equations and scores them against the records is not in this repository; only the aggregated values are provided.
- Rows "between replicates": agreement of the required number between two replicates of the simulation on the 72 development fields (same level in 83.3% of the pairs for the procedure in which crates are handed to a machine and 89.3% for the procedure in which crates are placed in the row; same or adjacent level in 99.4% for both). These values were aggregated from the per-run records of the development fields. Neither these records nor the scripts that produce and aggregate them are in this repository, and the values are not in the csv file.

集計済みの表 `figures_data/tab_baseline.csv` が、表の値（割合は小数）です。提案するモデルの行は、`model/validate.py score` が書く `need.csv`・`time.csv` を、収穫の手順（`way` が `hand`・`mech`）ごとに数えた値です（記録が要ります）。単純な容量の計算、有限の客の待ち行列、会議論文の式の行は、これらの式を計算して記録と比べる台本がこのリポジトリに無く、集計済みの値だけを置いています。「反復の間」の 2 行（検討用の 72 圃場で、2 つの反復の必要台数が同じ水準であった組は、機械に箱を渡す手順で 83.3%、箱を畝に置く手順で 89.3%、同じか隣の水準であった組は、どちらも 99.4%）は、検討用の圃場の 1 試行ごとの記録から集計した値です。その記録も、記録を作る台本・集計する台本も、このリポジトリに含まれておらず、csv にも入っていません。

### Required number of machines / 必要台数

The model is used to narrow the candidates for the required number to the level obtained and the levels adjacent to it, and the number is settled by evaluating these candidates in the simulation.

1. Compute the required number with the model (`need` in `model/model.py`; for the designs of Experiment 1, `uv run python model/validate.py model out/` writes `out/need_model.csv`).
2. Keep the level given by the model and the levels adjacent to it as candidates (`uv run python model/screen.py candidates out/need_model.csv out/candidates.csv`; no records needed).
3. Evaluate the candidates in the simulation with several replicates, starting from the level given by the model: if it satisfies the constraints go down one level at a time, otherwise go up, and stop where a level that satisfies the constraints lies just above one that does not (`settle` in `model/screen.py`). `uv run python model/screen.py count out/need.csv` counts, from the `need.csv` written by `model/validate.py score` (records needed), how often the candidates contain the required number of the simulation and how many levels the procedure evaluates. `uv run python model/screen.py selftest` checks the procedure against examples worked out by hand.

必要台数は、数理モデルで候補を、求めた水準とその前後 1 水準に絞り、その候補をシミュレーションで評価して確定します。(1) 数理モデルで必要台数を求めます（`model/model.py` の `need`）。(2) 求めた水準とその前後 1 水準を候補にします（`model/screen.py candidates`）。(3) 数理モデルの水準から始めて、制約を満たせば 1 水準ずつ下へ、満たさなければ上へ進み、満たす水準のすぐ下が満たさない所で止めます（`model/screen.py` の `settle`）。シミュレーションは複数回の反復で評価します。

### Equations and their implementation / 式と実装の対応

`model/EQUATIONS.md` lists the numbered equations of the paper, the equations without a number and the steps of the calculation described in the text, with the file and function that implement each.

論文の番号つきの式、番号の無い式、本文の計算の手順が、どのファイルのどの関数に在るかは、`model/EQUATIONS.md` にまとめています。

### Version used in the paper / 論文に対応する版

Version used in the paper: tag `____` (to be set at release).

論文に対応する版: タグ `____`（公開の時に記入）。

## Scope / 使える範囲

The work flow is not specific to grapes: where people pick by hand along rows, fill crates and carry them to a collection point, the picking rate, crate, yield and field dimensions can be replaced by those of the crop. The results in the paper were obtained for vineyards and must be recomputed for other crops. Not every work practice can be represented. Weather, machine breakdown, charging, breaks and fatigue are not modelled.

作業の流れは葡萄に固有ではなく、値を置き換えれば、畝に沿って手で収穫し箱で運ぶ作物に使えます。すべての現場の作業を表せるわけではありません。

## Relation to earlier work

The simulator extends the one developed for the authors' earlier conference paper.
