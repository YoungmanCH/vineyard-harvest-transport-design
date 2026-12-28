"""config パッケージ: 入力を読み込み・検証して使いやすいモデルに展開する公開窓口。

紛らわしい2つの「設定」の住み分け:
- **`params/`**     … 入力**データ**（YAML：各実験 <exp>/setup.yaml ＝世界＋実験ノブ、report.yaml ＝出力カタログ）
- **`src/config/`** … それを読む**コード**（schema=型定義 / loader=読込・検証 / conditions=DTO→domain 変換）

実験別の入力（physics・methods・掃引グリッド・出力）は 1 つの setup.yaml に同居し、各 run スクリプトが
`load_setup(name)` で明示ロードする（config 層は特定実験を import 時に読まない）。
"""
from .loader import load_setup, load_training_specs
from .schema import ExperimentSpec

__all__ = ["load_setup", "load_training_specs", "ExperimentSpec"]
