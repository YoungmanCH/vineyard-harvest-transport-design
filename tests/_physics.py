"""テスト専用の exp001 physics 参照値（旧 src/config/constants.py の置き換え）。

物理パラメータの単一ソースは実験入力 params/exp001。production コードは physics を注入して使うため
フラット定数を src/config には置かない（import 時に exp001 を読む副作用を避ける）。テストは exp001 の
具体値を期待値に使うので、ここで 1 度だけ読み出してフラットに展開する。
"""
from src.config import load_setup

_S = load_setup("exp001")

ROBOT_SPEED = _S.robot.speed
EXCHANGE_TIME = _S.robot.exchange_time
UNLOAD_TIME = _S.robot.unload_time
HARVEST_RATE = _S.picker.harvest_rate
WALK_SPEED_MEAN = _S.picker.walk_speed_mean
WALK_SPEED_CV = _S.picker.walk_speed_cv
SELF_UNLOAD_TIME = _S.picker.self_unload_time
REQUEST_DELAY = _S.picker.request_delay
CRATE_CAPACITY = _S.crate.capacity

FILL_TIME = 3600.0 / HARVEST_RATE          # 1 箱の純収穫時間 [s]（収穫速度 p̂ [箱/h] の逆数を秒に）
