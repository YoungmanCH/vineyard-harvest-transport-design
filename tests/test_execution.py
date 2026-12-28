"""§7.H: 実行基盤 imap_ordered の決定論（投入順保持＝逐次と byte 一致）と streaming 契約。

ProcessPool の map は投入順を保つので、seed 固定タスクなら結果は逐次の内包表記と完全一致する。
ここが全実験（sweep / exp003 / highN / batch_viz）の決定論を支える単一ガード。
"""
import types

from src.experiment.execution import default_workers, imap_ordered


def _square(x: int) -> int:        # spawn で pickle できる top-level 関数
    return x * x


def test_imap_ordered_preserves_submission_order():
    tasks = list(range(24))
    assert list(imap_ordered(_square, tasks)) == [_square(x) for x in tasks]


def test_imap_ordered_honors_workers():
    tasks = list(range(10))
    assert list(imap_ordered(_square, tasks, workers=1)) == [_square(x) for x in tasks]


def test_imap_ordered_is_streaming_generator():
    gen = imap_ordered(_square, [1, 2, 3])
    assert isinstance(gen, types.GeneratorType)        # eager（list）でなく stream
    assert list(gen) == [1, 4, 9]


def test_default_workers_at_least_one():
    assert default_workers() >= 1
