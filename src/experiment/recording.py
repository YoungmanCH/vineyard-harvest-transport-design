"""record-once の計画と入出力（設計04）: 「本ラン①のどのセルで・どの系列を・どこへ記録するか」の導出（純関数）と、
記録バンドルの直列化（gzip+pickle・magic/version 防衛・原子的書込）・RtTrace 合成。

導出は viz_jobs.build_jobs/group_jobs・batch_viz_rt.playback・SPATIAL_FRAME_STRIDE を再利用＝
detail/viz が実際に消費するキーと 1 bit もズレない（値の二重管理を断つ）。sim は回さない。main を持たない。
viz 系（matplotlib を引く）は build_record_plan 内の遅延 import＝worker が RecordSpec を unpickle しても軽い。
"""
from __future__ import annotations

import gzip
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from src.config.schema import ExperimentSpec, VizCellSpec, VizSpec
from src.domain.condition import Condition
from src.sim_rt.recorder import SeriesSpec
from src.sim_rt.runner import RecordedRun
from src.sim_rt.trace import RtTrace

if TYPE_CHECKING:                    # 注釈専用（実行時 import なし＝experiment→analysis の依存を作らない）
    from src.analysis.report import ReportSpec
    from src.domain.models.training_spec import TrainingSpec

Cell = tuple[str, str, str]          # (cond, training, method) = detail/viz/traces 共通のセルキー

SPATIAL_FRAME_STRIDE: int = 20       # 空間図のフレーム間引き（regen.py から移設。regen は alias import する）


def detail_series() -> SeriesSpec:
    """detail（T3 空間/タイムライン図）の系列キー。読む側（regen）と書く側（plan）の単一ソース。"""
    return SeriesSpec(stride=SPATIAL_FRAME_STRIDE, window=None)


@dataclass(frozen=True)
class RecordSpec:
    """1 セル分の記録指示（worker へ渡る＝picklable・軽量）。

    series    : 必要系列の和集合（順序は (stride, window) で正規化＝Bundle 再現性）
    with_paths: PathRecorder を挿すか。detail 系列を含むセルは True（軌跡図の厳密経路＝byte 一致の要）
    """
    out: Path
    series: tuple[SeriesSpec, ...]
    with_paths: bool


RecordPlan = dict[Cell, RecordSpec]


class RecordPlanError(ValueError):
    """plan の被覆前提が崩れている（config を直すか、当該セルを外す）。"""


def detail_cells(rspec: ReportSpec, setup: ExperimentSpec, conds: list[Condition]) -> set[Cell]:
    """regen_detail が record_detail を呼ぶセルの完全な写し（regen_detail のループと同じ交差規則）。

    spec（dist グリッド ∪ spatial_cells_resolved）は superset 宣言でよく、実在する conds と**交差**する
    （regen_detail は `by_key.get(...) is None: continue` で欠けを黙って飛ばす＝それと同一の集合を返す）。
    公開関数: regen_detail(traces=…) の欠損事前検査もこの同じ集合を使う（plan と検査のズレを断つ）。
    """
    d = rspec.detail
    if d is None:
        return set()
    by_key: set[tuple[str, str]] = {(c.name, c.training.name) for c in conds}
    trainings: list[str] = d.dist_trainings or ([d.dist_training] if d.dist_training else list(setup.trainings))
    grid: set[Cell] = {(cn, tr, m) for cn in d.dist_conds for tr in trainings
                       if (cn, tr) in by_key for m in setup.methods}
    covered: set[tuple[str, str]] = {(cn, tr) for cn in d.dist_conds for tr in trainings}
    extra: set[Cell] = {(c.cond, c.training, c.method) for c in rspec.spatial_cells_resolved
                        if (c.cond, c.training) not in covered and (c.cond, c.training) in by_key}
    return grid | extra


def _validate_viz_cell(c: VizCellSpec, setup: ExperimentSpec) -> None:
    """viz セルが「①の rep 0 の記録」で再現できることの検証（fail-fast・設計04 §3.2）。

    - seed ≠ setup.rt.seed → rep 0 の走りと別世界（個人差シナリオが違う）＝記録では再現不能
    - N/R 上書き → build_jobs が本ランに存在しない合成条件（例 C1_N4R2）を作る＝①に対応する sim が無い
    どちらも「黙って再シムに落ちる」ことは絶対にしない（基準7）。config を直すのが正。
    """
    if c.seed != setup.rt.seed:
        raise RecordPlanError(
            f"viz_cell {c.field}/{c.method}: seed={c.seed} ≠ rt.seed={setup.rt.seed}（rep 0 の記録で再現不能）")
    if c.N is not None or c.R is not None:
        raise RecordPlanError(
            f"viz_cell {c.field}/{c.method}: N/R 上書きは本ランに存在しない合成条件＝record-once の対象外"
            "（本ランの conditions に加えるか、セルを外す）")


def build_record_plan(rspec: ReportSpec, setup: ExperimentSpec, conds: list[Condition],
                      training_specs: dict[str, TrainingSpec], traces_dir: Path, *, u: float,
                      include_viz: bool = True) -> RecordPlan:
    """この u のツリーで detail/viz が必要とする記録の和集合を返す（設計04 §3.2）。

    - detail: detail_cells（regen_detail と同じ交差規則）→ detail_series()・with_paths=True（PathRecorder）
    - viz   : この u に落ちる viz_cells を **build_jobs → group_jobs で本番とまったく同じに展開**し、
              各グループの window から playback(setup.rt.dt, window, rspec.viz) の stride を採る
              （trace_run_rt と同じ式・同じ仕立て展開＝キーが 1 bit もズレない）
    - 1 セルが detail と viz の両方に載る場合、系列を併記して sim は 1 回。
    include_viz=False は「viz を出さないツリー」（output_formats.trace off / 該当セルなし）＝detail のみ記録。
    conds / training_specs は run_expNN が解決済みのものを渡す（ここで config を再読込しない＝DI）。
    """
    known: set[Cell] = {(c.name, c.training.name, m) for c in conds for m in setup.methods}
    acc: dict[Cell, set[SeriesSpec]] = {}
    paths: dict[Cell, bool] = {}

    for cell in detail_cells(rspec, setup, conds):
        acc.setdefault(cell, set()).add(detail_series())
        paths[cell] = True

    if include_viz:
        viz_part = viz_record_plan(list(rspec.viz_cells), rspec.viz, setup, conds, training_specs,
                                   traces_dir, u=u)
        for cell, spec in viz_part.items():
            if cell not in known:
                raise RecordPlanError(f"viz セル {cell} が本ランの条件×仕立て×方式に無い")
            acc.setdefault(cell, set()).update(spec.series)
            paths.setdefault(cell, False)

    return {cell: RecordSpec(out=bundle_path(traces_dir, cell),
                             series=tuple(sorted(series, key=_series_key)),
                             with_paths=paths[cell])
            for cell, series in acc.items()}


def _series_key(s: SeriesSpec) -> tuple[int, bool, tuple[float, float]]:
    return (s.stride, s.window is not None, s.window or (0.0, 0.0))


def viz_record_plan(cells: list[VizCellSpec], viz: VizSpec, setup: ExperimentSpec,
                    conds: list[Condition], training_specs: dict[str, TrainingSpec],
                    traces_dir: Path, *, u: float) -> RecordPlan:
    """viz_cells（この u に落ちるもの）だけから記録計画を作る（detail なし・ReportSpec を要しない・cea02）。

    build_record_plan の viz 部分と同一の導出（build_jobs → group_jobs → playback の stride）。
    記録は本ランの rep 0 に受動的に挿さり、描画はこの bundle からだけ行う（mp4 は計測した走りそのもの）。
    """
    from src.experiment.viz_jobs import level_match          # 遅延 import（viz_jobs は analysis.viz→matplotlib を引く）
    cells_here = [c for c in cells if level_match(c.u, u)]
    for c in cells_here:
        _validate_viz_cell(c, setup)
    if not cells_here:
        return {}
    from src.config.conditions import build_conditions
    from src.experiment.batch_viz_rt import playback         # stride の単一ソース（trace_run_rt と同じ式）
    from src.experiment.viz_jobs import build_jobs, group_jobs
    known: set[Cell] = {(c.name, c.training.name, m) for c in conds for m in setup.methods}
    try:
        jobs = build_jobs(cells_here, traces_dir,            # outdir はキー導出に不使用（out は bundle_path が組む）
                          conditions=build_conditions(setup, training_specs, setup.trainings[0]),
                          training_specs=training_specs,
                          setup=setup, hierarchical=True, viz_spec=viz)
    except KeyError as e:                                    # 条件名/仕立て名が本ランに無い（build_jobs 内で解決失敗）
        raise RecordPlanError(f"viz_cells の条件/仕立てが本ランに無い: {e}") from e
    acc: dict[Cell, set[SeriesSpec]] = {}
    for group in group_jobs(jobs):
        cond, method, _u, _seed, _out, window, _setup = group[0]
        cell: Cell = (cond.name, cond.training.name, method)
        if cell not in known:
            raise RecordPlanError(f"viz セル {cell} が本ランの条件×仕立て×方式に無い")
        stride, _fps, _spf, _x = playback(setup.rt.dt, window, viz)
        acc.setdefault(cell, set()).add(SeriesSpec(stride=stride, window=window))
    return {cell: RecordSpec(out=bundle_path(traces_dir, cell),
                             series=tuple(sorted(series, key=_series_key)), with_paths=False)
            for cell, series in acc.items()}


# ---- Bundle（1 セル 1 実行の全記録＋来歴）と save/load -----------------------------------------------

BUNDLE_VERSION: int = 2          # 2: seqs 撤去→harvest_events（設計00・all_bunches は RtTrace 派生）。旧 1 は load が明示エラー→①再実行
_MAGIC: bytes = b"RTB1"          # unpickle 前に読む 4 byte（version 検査を pickle 互換性に依存させない）


class BundleError(RuntimeError):
    """破損・版不一致・欠損。メッセージは常に「削除して①を record_plan 付きで再実行」を指す。"""


@dataclass(frozen=True)
class Bundle:
    """1 セル 1 実行の全記録＋来歴。metrics は **Metrics dataclass のまま**（dict にしない）＝
    regen_detail の `asdict(mt_)` / `mt_.makespan_s` が無改修で通る（設計04 改訂2版 修正点7）。"""
    version: int
    cell: Cell
    u: float
    seed: int
    harvest_mode: str
    run: RecordedRun

    def trace(self, series: SeriesSpec, *, with_tracks: bool = False) -> RtTrace:
        """series のフレームから RtTrace を合成する（保存は 1 回・読み手が形を選ぶ）。

        with_tracks=True （detail）: picker_tracks/robot_tracks を載せる＝record_detail の返り値と完全一致。
        with_tracks=False（viz）  : tracks は空 ()＝record_condition（trace_run_rt）の返り値と完全一致。
        ここを分けるのが等価連鎖（設計04 §4）の要（viz の RtTrace に tracks を載せると trace_run_rt と不一致）。
        harvest_events は tracks と違い**常時**載せる（系列非依存の全行程データ）。all_bunches は RtTrace が導出（設計00 D13）。
        """
        r = self.run
        return RtTrace(
            field_W=r.field_W, field_H=r.field_H, depot=r.depot,
            frames=r.frames_by_series[series], makespan=r.metrics.makespan_s,
            harvest_events=r.harvest_events, lane_pitch=r.lane_pitch,
            robot_cross_rows=r.robot_cross_rows,
            picker_tracks=r.picker_tracks if with_tracks else (),
            robot_tracks=r.robot_tracks if with_tracks else (),
        )


def bundle_path(traces_dir: Path, cell: Cell) -> Path:
    """バンドルの置き場所の単一ソース（書き手 plan と読み手 regen/viz が共有＝パス規約の二重管理を断つ）。"""
    return traces_dir / cell[0] / cell[1] / f"{cell[2]}.pkl.gz"


def save(path: Path, bundle: Bundle) -> None:
    """一時ファイルへ書いて os.replace＝原子的（worker が中断されても壊れた .pkl.gz を残さない）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wb") as f:
        f.write(_MAGIC)
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load(path: Path) -> Bundle:
    """magic/version 不一致・破損は BundleError（明示エラー）＝黙って再シムに落ちない（基準7）。"""
    if not path.exists():
        raise BundleError(f"{path}: バンドルが無い（①を record_plan 付きで再実行）")
    try:
        with gzip.open(path, "rb") as f:
            if f.read(len(_MAGIC)) != _MAGIC:
                raise BundleError(f"{path}: 旧形式または非バンドル（削除して再記録）")
            b = pickle.load(f)
    except BundleError:
        raise
    except Exception as e:                      # gzip 破損・pickle のコード改名（zone/adjacent 改名の実例あり）等
        raise BundleError(f"{path}: 読込失敗（削除して再記録）: {e}") from e
    if not isinstance(b, Bundle) or b.version != BUNDLE_VERSION:
        raise BundleError(f"{path}: version 不一致（削除して再記録）")
    return b
