# Verification of the simulator / シミュレーターの検証

Each row is a condition for which the result is known without the simulator. No parameter was adjusted.
どの行も、シミュレーターを使わずに結果が分かる条件です。値の調整はしていません。

| Condition / 条件 | Expected / 期待 | Where / 確かめた所 |
|---|---|---|
| Transport distance zero / 運搬距離 0 | No loss from transport / 運搬の損失が無くなる | `tests/test_sim_rt.py::test_edge_T1_zero_eff_near_one` |
| Ample machines (load ratio ≤ 0.3) / 機械に余裕 | Completion time = picking time / 完了時間 = 収穫の時間 | 1,645 designs: ratio 1.01 (median), 0.98–1.03 (5–95%) |
| Too few machines or fast picking (load ratio > 2) / 機械が不足、または収穫が速い | Completion time = transport time / 完了時間 = 運搬に要する時間 | 6,201 designs: ratio 1.00 (median), 0.96–1.23 (5–95%) |
| No variation between pickers / 作業者の個人差 0 | Same result for every seed / 乱数の種によらず同じ | `tests/test_sim_rt_stochastic.py::test_u0_multiseed_zero_variance` |
| One picker, no robot / 1 人、ロボットなし | Sum of the action times / 動作の時間の和 | `tests/test_cea01_base_fix.py::test_single_picker_matches_the_sum`, `tests/test_cea08_field_inputs.py::test_one_picker_matches_the_sum` |
| One robot, one crate or two crates per trip / 1 台、1 往復 1 箱または 2 箱 | Sum of the action times / 動作の時間の和 | `tests/test_cea07_crate_buffer.py::test_one_crate_matches_the_sum`, `tests/test_cea02_milkrun.py::test_one_tour_of_two_crates_matches_the_sum` |
| All validation runs / 検証用の全試行 | Delivered mass = yield of the block / 届いた質量 = 区画の収量 | 177,744 of 177,744 runs (tolerance 1e-6 kg; checked in `run_final_a.run_one`) |
| All validation runs / 検証用の全試行 | Completion is not before the end of picking / 完了は収穫の終了以降 | 177,744 of 177,744 runs |

The load ratio is defined in the paper; the values for rows 2 and 3 are in `figures_data/V_rho.csv` (crates placed in the row).
負荷比の定義は論文に在り、2・3 行目の値は `figures_data/V_rho.csv`（箱を畝に置く手順）で確かめられます。
