"""タスク列の決定論的実行基盤（§7.H）。

実験ごとの反復ロジック（method 格子／u 掃引／N×R 格子）は各 src/experiment 関数が持ち、ここは
「独立タスクを ProcessPool で投入順に流す」実行詳細だけを担う＝全実験が共有する唯一の並列足場。
投入順保持（ex.map）なので seed 固定タスクなら結果は逐次と byte 一致する。
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def default_workers() -> int:
    """既定の並列度＝物理コア数−1（最低1・重い fork を避けて1コア余す）。"""
    return max(1, (os.cpu_count() or 2) - 1)


def imap_ordered(
    fn: Callable[[T], R],
    tasks: Iterable[T],
    *,
    workers: int | None = None
) -> Iterator[R]:
    """tasks を ProcessPool で実行し、結果を**投入順**で yield する（逐次と byte 一致）。

    generator＝消費側は stream で受けられる（eager が要るなら list(...)）。pool は反復中だけ開き、
    消費完了・中断・例外いずれでも with の退出で閉じる。workers 既定は default_workers()。
    """
    with ProcessPoolExecutor(max_workers=workers or default_workers()) as ex:
        yield from ex.map(fn, tasks)
