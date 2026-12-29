"""sim_rt: 収穫・運搬の動態エンジン（sim_rt・tick・座標ベース）。

責務分離（engine refactor [18] の踏襲）: engine=実行のみ／agents=遷移／clock=時間／kinematics=座標・速度
／state=世界の状態／metrics=結果。legacy DES は src/sim（別物）。
"""
