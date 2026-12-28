"""設定アーキテクチャの番兵（計画書 §7.E/§7.G）。今回の事故クラスを構造的に固定する。

- YAML 重複キー = error（safe_load の last-wins 黙認＝trainings が黙って化けた事故の再発防止）。
- behavior 回帰: exp003 のみ休憩 ON・各実験 config の output_formats（trace/tables 既定 OFF）。
- physics 番兵: 共有 physics（conditions/picker/robot/crate）を固定（実験別分離後はドリフト検知に流用）。
"""
import pytest

from src.config import load_setup
from src.analysis.report import load_report_spec
from tests._world import SPEC
from src.config.loader import load_yaml


def test_duplicate_yaml_key_raises(tmp_path):
    """重複トップレベルキーは error（last-wins で黙認しない）。"""
    p = tmp_path / "dup.yaml"
    p.write_text("trainings: [overhead, vsp]\ntrainings: [overhead]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重複キー"):
        load_yaml(p)


def test_duplicate_nested_key_raises(tmp_path):
    """ネストした重複キーも error。"""
    p = tmp_path / "dup.yaml"
    p.write_text("breaks:\n  enabled: false\n  enabled: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重複キー"):
        load_yaml(p)


def test_only_exp003_has_breaks_on():
    """休憩は exp003 のみ ON（設計空間の現実的評価）。exp001/002 は休憩なしのクリーン基準（breaks.enabled に一本化）。"""
    assert load_setup("exp003").breaks.enabled is True
    assert load_setup("exp001").breaks.enabled is False
    assert load_setup("exp002").breaks.enabled is False


def test_output_formats_are_per_experiment_default_off():
    """出力 ON/OFF は**各実験 setup.yaml**（共有 report から撤去）。trace/tables 既定 OFF・figures_png ON。"""
    for e in ("exp001", "exp002", "exp003"):
        of = load_setup(e).output_formats
        assert of.trace is False, e
        assert of.tables is False, e
        assert of.figures_png is True, e


def test_method_catalog_is_single_source():
    """方式表示名・bold は report.yaml の catalog が単一ソース。run_exp001/exp002 が同じ語彙を見る（二重定義禁止）。"""
    import run_exp001 as r1
    import run_exp002 as r2
    cat = load_report_spec("exp001")
    assert r1.ORDER9 == [(cat.method_label[c], c) for c in cat.method_order]   # exp001 ORDER は catalog 由来
    assert r1.BOLD == cat.bold_methods                                         # exp001 bold は catalog
    cat2 = load_report_spec("exp002")
    assert r2._JP2CODE == {label: code for code, label in cat2.method_label.items()}   # exp002 jp2code も catalog
    # 太字対象は self_transport / wait_aware_reject を除く（機構が別）
    assert "self_transport" not in cat.bold_methods and "wait_aware_reject" not in cat.bold_methods


def test_report_and_setup_methods_agree():
    """方式カタログ（report.yaml）＝実行集合（setup.yaml）。spatial_methods: all の参照先がドリフトしない番兵。"""
    assert load_report_spec("exp004").method_order == load_setup("exp004").methods


def test_sim_uses_injected_params_not_global():
    """sim は注入 params(physics) を使い global 定数を読まない（DI）。robot.speed を上げると待ちが減る。"""
    from tests._world import CONDITIONS
    from src.dispatchers import get_dispatcher
    from src.sim import Simulator
    from src.analysis.metrics import Metrics
    base = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run())  # 既定=SPEC
    fast = SPEC.model_copy(update={"robot": SPEC.robot.model_copy(update={"speed": SPEC.robot.speed * 4})})
    m = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), fast).run())
    assert m.mean_wait < base.mean_wait          # 速いロボ＝待ち減＝注入 params が効く（global 直読みでない）


def test_physics_fingerprint_is_pinned():
    """共有 physics の固定（実験間で同一の世界）。実験別分離後は per-exp 比較に流用してドリフト検知。"""
    assert [(c.name, c.width, c.length, c.pickers, c.robots) for c in SPEC.conditions] == [
        ("C1", 50.0, 60.0, 3, 1), ("C2", 100.0, 100.0, 5, 3), ("C3", 150.0, 200.0, 12, 12)]
    assert SPEC.picker.harvest_rate == 3.5
    assert SPEC.robot.speed == 0.5
    assert SPEC.crate.capacity == 20.0
    assert SPEC.trainings == ["overhead", "vsp"]
