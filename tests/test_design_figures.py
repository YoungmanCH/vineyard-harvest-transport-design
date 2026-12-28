"""7.D④: 設計空間 figures（figures.design_space）の TDD（軽量 smoke）。

実験固有の選択（fields/methods/rfix/代表セル）は run_* が config から渡す。ここでは
design_space が「選択を受けて 12 図を outdir に生成し名前を返す」契約を最小データで確認する
（PNG の byte 一致は実 runs.csv に対し別途検証する）。
"""
from src.analysis import figures


def _rows():
    rows = []
    for n in (1, 2):
        for r in (1, 2):
            for m in ("fifo", "predictive_oracle", "round_robin"):
                rows.append({"field": "C1", "method": m, "N": str(n), "R": str(r), "ok": "1",
                             "rho": "1.0", "mean_wait": "10", "Eff": "0.5", "util": "0.5",
                             "wait_p_gap": "1.0", "n_active": str(r)})
    return rows


def test_design_space_generates_named_figures(tmp_path):
    made = figures.design_space(
        _rows(), fields=["C1"], methods=["fifo", "predictive_oracle", "round_robin"],
        rfix={"C1": 1}, cells=[("C1", 1, 1, "test")], outdir=tmp_path,
        focus_methods=["fifo", "predictive_oracle"], field_colors={"C1": "tab:blue"})
    assert "rho_vs_wait.png" in made and "method_compare.png" in made
    assert len(made) == 12
    assert all((tmp_path / n).exists() for n in made)


def test_training_dir_subfolder_rule(tmp_path):
    """複数仕立て→base/<training> サブフォルダ・単一仕立て→base 直下（全実験共通の図配置規則）。"""
    assert figures.training_dir(tmp_path, "vsp", ["overhead", "vsp"]) == tmp_path / "vsp"
    assert figures.training_dir(tmp_path, "overhead", ["overhead"]) == tmp_path     # 単一は直下
    assert (tmp_path / "vsp").is_dir()                                              # 作って返す
