"""各 params/<exp>/ が自己完結（1 つの setup.yaml ＝世界＋実験ノブ、report.yaml ＝出力カタログ、training/）。

§7.E/Q3 の決定「設定を実験別に完全分離・setup.yaml に一本化」の最終形。config.yaml は setup.yaml へ統合、
方式カタログ methods.yaml は report.yaml へ統合（いずれも廃止）。physics/conditions/trainings/methods/掃引/
出力は各実験の setup.yaml が own（per-exp 自己完結＝確実に正しい実験設定を個別操作できる）。
"""
from pathlib import Path

from src.config import load_setup, load_training_specs
from src.analysis.report import load_report_spec

PARAMS = Path(__file__).resolve().parents[1] / "params"
EXPS = ["exp001", "exp002", "exp003"]


def test_each_experiment_owns_its_files():
    for n in EXPS:
        d = PARAMS / n
        assert (d / "setup.yaml").exists(), f"{n}/setup.yaml が無い"
        assert (d / "report.yaml").exists(), f"{n}/report.yaml が無い"
        assert (d / "training" / "overhead.yaml").exists()
        assert (d / "training" / "vsp.yaml").exists()
        assert not (d / "config.yaml").exists(), f"{n}/config.yaml は setup.yaml へ統合のはず"


def test_obsolete_files_removed():
    assert not (PARAMS / "setup.yaml").exists(), "共有 setup.yaml は廃止のはず"
    assert not (PARAMS / "report.yaml").exists(), "共有 report.yaml は廃止のはず"
    assert not (PARAMS / "training").exists(), "共有 training/ は廃止のはず"
    assert not (PARAMS / "methods.yaml").exists(), "methods.yaml は report.yaml へ統合のはず"


def test_each_experiment_loads_its_own_setup():
    for n in EXPS:
        spec = load_setup(n)                                 # params/<n>/setup.yaml（世界＋ノブ）
        tspecs = load_training_specs(n)                      # params/<n>/training/
        rspec = load_report_spec(n)                          # params/<n>/report.yaml（指標＋カタログ）
        assert spec.robot.speed == 0.5                       # 世界
        assert list(spec.trainings) == ["overhead", "vsp"]
        assert spec.methods and len(spec.methods) == 9       # 実験ノブ（統合された config）
        assert set(tspecs) == {"overhead", "vsp"}
        assert any(m.key == "Eff" for m in rspec.metrics)    # 出力カタログ
        assert len(rspec.methods) == 9                       # 方式カタログ（統合された methods.yaml）
