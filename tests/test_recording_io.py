"""recording.Bundle の save/load（設計04 §3.4）の TDD: 往復等価・magic/version 防衛・原子的書込・trace 合成。"""
from __future__ import annotations

import dataclasses
import gzip

import pytest

from src.experiment import recording
from src.sim_rt import runner
from src.sim_rt.policy import get_policy
from tests._recording import small_setup


@pytest.fixture(scope="module")
def bundle() -> recording.Bundle:
    """小型 sim 1 本の実記録から Bundle を作る（合成でなく実物＝dataclass 一式の直列化を通す）。"""
    setup, _tspecs, conds, _rspec = small_setup(("fifo",))
    rec = runner.run_recorded(conds[0], setup, get_policy("fifo"), setup.rt.dt, setup.rt.max_time,
                              u=setup.rt.u, seed=setup.rt.seed,
                              series=(recording.detail_series(),), with_paths=True)
    return recording.Bundle(version=recording.BUNDLE_VERSION, cell=("C4", "overhead", "fifo"),
                            u=setup.rt.u, seed=setup.rt.seed, harvest_mode="zone", run=rec)


def test_roundtrip_equality_and_atomicity(tmp_path, bundle):
    """save→load 等価（frames/events/tracks/stats/Metrics dataclass 一式）。.tmp を残さない（原子的書込）。"""
    path = recording.bundle_path(tmp_path, bundle.cell)
    recording.save(path, bundle)
    assert path.exists()
    assert not path.with_suffix(path.suffix + ".tmp").exists()     # tmp→os.replace 済み
    loaded = recording.load(path)
    assert loaded == bundle                                        # dataclass 等価＝全記録の往復保存
    assert loaded.run.metrics == bundle.run.metrics


def test_bundle_path_convention(tmp_path, bundle):
    """パス規約 <traces>/<cond>/<training>/<method>.pkl.gz は bundle_path が単一ソース。"""
    p = recording.bundle_path(tmp_path, ("C4", "overhead", "fifo"))
    assert p == tmp_path / "C4" / "overhead" / "fifo.pkl.gz"


def test_trace_composition_tracks_by_reader(tmp_path, bundle):
    """RtTrace 合成: detail=tracks あり（record_detail と同形）／viz=tracks 空（trace_run_rt と同形）＝等価連鎖 §4。"""
    detail_tr = bundle.trace(recording.detail_series(), with_tracks=True)
    viz_tr = bundle.trace(recording.detail_series(), with_tracks=False)
    assert detail_tr.picker_tracks == bundle.run.picker_tracks and detail_tr.picker_tracks   # 厳密経路つき
    assert viz_tr.picker_tracks == () and viz_tr.robot_tracks == ()                          # viz は tracks 空
    assert detail_tr.frames == viz_tr.frames                       # フレームは同一保存を共有（複製しない）


def test_load_missing_is_bundle_error(tmp_path):
    with pytest.raises(recording.BundleError, match="バンドルが無い"):
        recording.load(tmp_path / "nai.pkl.gz")


def test_load_rejects_non_bundle_magic(tmp_path):
    p = tmp_path / "junk.pkl.gz"
    with gzip.open(p, "wb") as f:
        f.write(b"JUNKJUNKJUNK")
    with pytest.raises(recording.BundleError, match="旧形式または非バンドル"):
        recording.load(p)


def test_load_rejects_version_mismatch(tmp_path, bundle):
    bad = dataclasses.replace(bundle, version=recording.BUNDLE_VERSION + 999)
    p = recording.bundle_path(tmp_path, bad.cell)
    recording.save(p, bad)
    with pytest.raises(recording.BundleError, match="version 不一致"):
        recording.load(p)


def test_load_rejects_corrupt_payload(tmp_path, bundle):
    p = recording.bundle_path(tmp_path, bundle.cell)
    recording.save(p, bundle)
    raw = p.read_bytes()
    p.write_bytes(raw[: len(raw) // 2])                            # gz を途中で切る＝破損
    with pytest.raises(recording.BundleError):
        recording.load(p)
