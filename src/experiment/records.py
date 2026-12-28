"""記録（frozen dataclass）を CSV に出すための共通部品: 1 段に開く・列名を検査する・列を選ぶ・書く。

列名は report.yaml が単一の出所で、Python は列名を持たない。綴り違いは check_columns が実行の冒頭で止める。
01-crew-size の crew_results.py と同じ関数（1 か所へ寄せるのは別の作業）。
"""
from __future__ import annotations

import logging
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import get_type_hints

from .results import write_csv


def record_columns(cls: type) -> list[str]:
    """記録の型が CSV に出せる列名（入れ子の dataclass は 1 段に開く）。"""
    hints = get_type_hints(cls)
    out: list[str] = []
    for f in fields(cls):
        t = hints[f.name]
        out += record_columns(t) if is_dataclass(t) else [f.name]
    return out


def flatten(record: object) -> dict[str, object]:
    """記録 1 件を 1 段の dict に開く（入れ子の dataclass を展開）。"""
    out: dict[str, object] = {}
    for f in fields(record):
        v = getattr(record, f.name)
        out.update(flatten(v) if is_dataclass(v) else {f.name: v})
    return out


def check_columns(spec: dict[str, tuple[list[str], type]]) -> None:
    """{名前: (列, 記録の型)} の列名が記録のフィールドに実在するかを検査する（sim の前に呼ぶ）。"""
    for name, (cols, cls) in spec.items():
        unknown = set(cols) - set(record_columns(cls))
        if unknown:
            raise ValueError(f"report.yaml columns.{name} に無い列がある: {sorted(unknown)}")


def write_records(path: Path, records: list[object], cols: list[str]) -> None:
    """記録列を report.yaml の列だけ選んで CSV に書く。"""
    rows = [{k: row[k] for k in cols} for row in (flatten(r) for r in records)]
    write_csv(path, rows, cols)
    logging.info("wrote %s (%d rows)", path, len(rows))
