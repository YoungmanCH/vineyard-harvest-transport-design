"""実行ツリーの再現性メタ（meta.json）— sim_rt 系 run_exp005/006/007 の共有 writer。

DES 経路（results.py の _write_meta）とは別物。rt のツリー（speed_<v>/u_<u>/）単位に
「どの条件・方式・速度・u/seed で回したか」を 1 ファイルで残す＝結果の来歴。
exp007 Phase 2 の「on-disk 結果と現 setup の突き合わせ」（設計 03 §D の将来課題）の足場。
設計 projects/exp007/04 §D。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from src.config.schema import ExperimentSpec
from src.domain.condition import Condition


def rt_meta(exp: str, setup: ExperimentSpec, conds: list[Condition],
            extra: dict[str, object] | None = None) -> dict[str, object]:
    """meta.json の内容を組む純関数（I/O なし＝テスト容易）。

    setup は掃引上書き後（speed_setup/u_setup 適用済み）を渡す＝robot_speed/u はこのツリーの実効値。
    exp 固有の軸（robot_speed_levels・u_levels・rho_conds 等）は extra で足す。
    rt/methods は Exp004 以降の Config 側フィールド（注釈はコードベース慣習で ExperimentSpec）。
    """
    meta: dict[str, object] = {
        "exp": exp,
        "robot_speed": setup.robot.speed,                     # 実効速度（上書き後）
        "u": setup.rt.u, "seed": setup.rt.seed, "n_reps": setup.rt.n_reps,
        "dt": setup.rt.dt, "max_time": setup.rt.max_time,
        "breaks_enabled": setup.breaks.enabled,
        "harvest_mode": getattr(setup, "harvest_mode", None), # exp005 は None（暗黙 zone）
        "conditions": sorted({c.name for c in conds}),
        "trainings": list(setup.trainings),
        "methods": list(setup.methods),
    }
    if extra:
        meta.update(extra)
    return meta


def write_rt_meta(path: Path, exp: str, setup: ExperimentSpec, conds: list[Condition],
                  extra: dict[str, object] | None = None) -> None:
    """rt_meta を path（<tree>/data/meta.json）へ書く（親ディレクトリは作る）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rt_meta(exp, setup, conds, extra), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    logging.info("wrote %s", path)
