"""テスト専用の exp001 解決済み設定と既定条件（旧 module global SPEC / CONDITIONS の置き換え）。

production は physics を明示注入するため import 時グローバルを廃止した。テストは exp001 を固定の基準
として使うので、ここで 1 度だけ読み出す。CONDITIONS は既定仕立て overhead（trainings[0]）で構築する
（旧 CONDITIONS と同一＝byte 中立）。
"""
from src.config import load_setup, load_training_specs
from src.config.conditions import build_conditions

SPEC = load_setup("exp001")
TRAINING_SPECS = load_training_specs("exp001")
CONDITIONS = build_conditions(SPEC, TRAINING_SPECS, "overhead")
