"""操作画面。芯（src/）・数理モデル（model/model.py）・費用の定義（pick6.py）は、呼び出すだけで変えない。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "model"), str(ROOT)):          # model.py・pick6.py・run_final_a.py を import できるように
    if _p not in sys.path:
        sys.path.insert(0, _p)
