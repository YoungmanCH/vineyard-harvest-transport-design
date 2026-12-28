"""report.yaml（出力カタログ）の検証スキーマ＋それに従う要約整形。

2 つの責務を 1 モジュールに持つ（どちらも「report.yaml という出力仕様」を扱うため統合）:
1. **スキーマ**: report.yaml を pydantic で検証（ReportSpec=全体 / MetricSpec=指標1つ / FigureSpec=図1つ
   ＋方式/仕立ての表示語彙）。出力 ON/OFF（output_formats）は各 setup.yaml の `OutputFormats`。
2. **要約整形（純粋）**: 検証済み ReportSpec に従い RunRecord 群を要約行/表/テキストへ整形する
   （summary_row / summary_frame / summary_text、生データ frame）。指標の計算自体は metrics.Metrics が単一
   ソースで、ここは「どの指標を・どの単位/桁で並べるか」に従うだけ（ファイル書き込みは experiment.results）。
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field as PField

# 重複キー=error の共通ローダ（report.yaml も同窓口に）
from ..config.loader import load_yaml
# report.yaml の検証に使う「形」の定義は config.schema が単一ソース（analysis→config は既存依存）。
from ..config.schema import (
    DesignFiguresSpec,
    DesignSummarySpec,
    Exp001TablesSpec,
    MethodEntry,
    SummaryCellsSpec,
    TablesSpec,
    TrainingLabel,
    VizCellSpec,
    VizSpec,
)
from ..sim.records import RunRecord
from .metrics import Metrics


class _Strict(BaseModel):
    """未知キーを禁止する pydantic 基底（report.yaml のタイポ・古いキーを検証時に弾く）。"""
    model_config = ConfigDict(extra="forbid")


class MetricSpec(_Strict):
    """要約に出す指標 1 つの宣言（report.yaml の metrics[] の 1 要素）。

    「どの指標を・どの見出し/単位/桁で・どの単位変換で出すか」をデータとして宣言する
    （表示一覧をコードに手書きせず report.yaml に単一ソース化する）。
    """
    key: str                        # 出力列名（summary.csv の列・summary.txt の見出しの基）
    label: str                      # summary.txt の見出し（人が読む日本語ラベル）
    unit: str                       # 単位（表示用。例 s / h / "-"）
    precision: int = PField(ge=0, default=3)   # summary.txt の小数桁
    group: str                      # 指標の分類（crate / picker / robot / total / design）
    kind: str                       # measured（計算指標）| design（設計値）
    source: str | None = None       # 値の取得元: Metrics の属性名 or "design.X"（省略時は key）

    # 表示値 = 生値 / scale（1=変換なし＝int 保持）
    scale: float = PField(default=1.0, gt=0)
    display: bool = True             # summary.txt（人が読む表）に出すか（csv は常に全 metrics）


class FigureSpec(_Strict):
    """生成する図 1 つの宣言（report.yaml の figures[] の 1 要素）。

    DES（exp001-003）は key だけで figures.REGISTRY を引く。sim_rt（exp004）は kind/metric/category…で
    analysis.rt.catalog が dispatch する（描く図を report.yaml に単一ソース化＝コードに直書きしない）。
    """
    key: str          # 図の識別子（DES は REGISTRY キー／sim_rt は出力名の基）
    title: str = ""   # 図タイトル（任意）

    # --- sim_rt（analysis.rt）用。DES figure では未指定（None）。 ---
    kind: str | None = None      # bar_by_method | bar_by_trellis | curve_vs_scale | curve_vs_rho | scatter
    metric: str | None = None    # summary_rt の列（指標名＝metrics.py 語彙）
    ylabel: str = ""             # y 軸ラベル（単位付き）
    xlabel: str = ""             # x 軸ラベル（単位付き。主に scatter 用。未指定なら x_metric 名）
    desc: str = ""               # gallery 用の 1 行説明（この図で何がわかるか）
    category: str | None = None  # 出力サブフォルダ（efficiency/travel/timing/breakpoint）
    per_worker: bool = False     # 値を N で割り一人あたりにする（移動の公平比較）
    method: str | None = None    # bar_by_trellis の代表方式（既定 fifo）
    conds: list[str] | None = None  # curve_vs_scale/curve_vs_rho の x に使う条件（掃引集合の単一ソース。未指定＝在る全条件）
    x_metric: str | None = None  # scatter の x 軸の指標（summary_rt 列）
    y_metric: str | None = None  # scatter の y 軸の指標（summary_rt 列）
    x_dir: str | None = None     # scatter の x の望ましい方向 'min'|'max'（両方指定で Pareto 前線を描く）
    y_dir: str | None = None     # scatter の y の望ましい方向 'min'|'max'


class SpatialCell(_Strict):
    """空間図（T3）を作る代表セル（report.yaml detail.spatial_cells の 1 要素）。"""
    cond: str
    training: str
    method: str


class DetailSpec(_Strict):
    """detail 図（per-crate 分布 T2・空間 T3）の対象宣言。重いので代表条件/セルに絞る（設定が単一ソース）。"""
    dist_conds: list[str] = PField(default_factory=list)             # 分布図を作る条件（全方式）
    dist_training: str | None = None                                # 旧: 分布図の代表仕立て（dist_trainings 未指定時の単一）
    dist_trainings: list[str] | None = None                         # 分布/公平性を作る仕立て（複数可。未指定=dist_training か全 trainings）
    spatial_cells: list[SpatialCell] = PField(default_factory=list)  # 空間図（軌跡/ヒート/レイアウト）の明示代表セル（後方互換/上書き）
    spatial_methods: list[str] | Literal["all"] | None = None        # 空間図の方式：all=method_order 全部 / リスト=部分 / None=spatial_cells のみ
    fig_desc: dict[str, str] = PField(default_factory=dict)          # detail 図タイプ→1行説明（gallery 用。type=crates_over_time 等）


class VariabilitySpec(_Strict):
    """u 横断（ばらつき）出力の宣言（sim_rt・exp006 設計03）。run_exp006 が読む＝run に選択をベタ書きしない。

    std/median＝集計に <k>_std/<k>_median を残すか。*_metrics/*_methods＝どの図に何を出すか。fig_u＝フル図を作る u
    （None=全 u。summary は常に全 u＝横断図の素）。空リストの図は生成されない（opt-in）。
    """
    std: bool = True
    median: bool = False
    ci_metrics: list[str] = PField(default_factory=list)          # CI 帯付き曲線（線=条件）の指標
    ci_methods: list[str] = PField(default_factory=list)          # CI 帯付き曲線を出す方式（方式ごと 1 図/仕立て/指標）
    separation_methods: list[str] = PField(default_factory=list)  # 分離図（線=方式）に重ねる方式
    separation_metrics: list[str] = PField(default_factory=list)  # 分離図の指標
    dist_metrics: list[str] = PField(default_factory=list)        # seed 箱ひげの指標
    fig_u: list[float] | None = None                             # フル図を作る u（None=全 u）


class GapSpec(_Strict):
    """新旧 gap 出力の宣言（実験非依存・設計 projects/exp008/06 §3.3）。run が読む＝run に選択定数を置かない。

    new_methods＝「新方式」とみなす方式（既存＝setup.methods − new_methods。⊆ setup.methods は run 側で検査）。
    metrics＝gap を出す指標と方向（max=大きいほど良い/min=小さいほど良い）。節が無ければ gap は出ない（opt-in）。
    """
    new_methods: list[str] = PField(min_length=1)
    metrics: dict[str, Literal["max", "min"]] = PField(min_length=1)


class CiSpec(_Strict):
    """CRN ペア差 95% CI の合否閾値（exp008 doc07 §1.3b・§5）。

    方式対・指標は**宣言させない**（宣言漏れ＝黙落の罠・設計書01 §5.2 を構造的に排除）: ci.py は全方式対 ×
    variability.dist_metrics × 全セルを無条件に ci_rt.csv へ総当たり出力する。ここに置くのは run が
    P7-1（等価マージン）／P7-2（交差決着の条件）の OK/NG を印字するための閾値 2 つだけ＝後処理の入力であり、
    シミュレーションには一切影響しない（queueing.validation と同型）。
    """
    equivalence_margin_eff: float = PField(gt=0)               # P7-1 の実務的等価マージン（Eff）
    crossing_conds: list[str] = PField(default_factory=list)   # 交差決着を判定する条件（P7-2）


class ReportSpec(_Strict):
    """report.yaml 全体＝出力カタログ（指標/図 ＋ 方式・仕立ての表示語彙）。出力 ON/OFF は setup.yaml の OutputFormats。

    方式カタログ（methods/trainings）は旧 params/methods.yaml を統合したもの（表示名・順序・太字・最小作業者数の
    単一ソース。各実験 report.yaml が own＝per-exp 自己完結）。run_* は派生 property で参照しベタ書きしない。
    """
    metrics: list[MetricSpec] = PField(min_length=1)           # 出力する指標（最低1つ必須）
    figures: list[FigureSpec] = PField(default_factory=list)   # 生成する図（無くてもよい）

    # 方式の表示語彙（code/label/bold/min_n）
    methods: list[MethodEntry] = PField(min_length=1)

    # 仕立ての表示語彙（name/label）
    trainings: list[TrainingLabel] = PField(min_length=1)

    # ===== 出力「仕様」（どう report/出力するか）。出力 ON/OFF は setup.yaml の OutputFormats =====
    # 実験ごとに使う分だけ宣言（全 Optional）。grid（条件/方式）への参照は名前で行う。
    viz: VizSpec = PField(default_factory=VizSpec)                     # gif 描画の既定（fps/倍速/frames）
    viz_cells: list[VizCellSpec] = PField(default_factory=list)        # 代表セルの 2D viz（trace 時）
    tables: Exp001TablesSpec | TablesSpec | None = None               # ノート表 refill（exp001=blocks / exp002=docs）
    snapshot_u: float | None = None                                   # 断面レポートの代表 u（exp002・u_levels 内）
    design_figures: DesignFiguresSpec | None = None                   # 設計空間 figures の選択（exp003・旧 figures）
    design_summary: DesignSummarySpec | None = None                   # R* 集計 design_summary.csv（exp003）
    summary_cells: SummaryCellsSpec | None = None                     # 代表セル要約 field_summary.csv（exp003）
    detail: DetailSpec | None = None                                  # detail 図（per-crate 分布 T2・空間 T3）の対象（sim_rt）
    variability: VariabilitySpec | None = None                        # u 横断ばらつき出力（CI 帯/分離/箱ひげ・exp006 設計03）
    gap: GapSpec | None = None                                        # 新旧 gap 出力（exp008 設計06。無ければ出さない）
    ci: CiSpec | None = None                                          # CRN ペア差 95% CI（exp008 doc07 §5。無ければ出さない）

    @property
    def method_label(self) -> dict[str, str]:
        return {m.code: m.label for m in self.methods}         # code → 日本語表示名

    @property
    def method_order(self) -> list[str]:
        return [m.code for m in self.methods]                  # カタログ順（表の表示順）

    @property
    def bold_methods(self) -> set[str]:
        return {m.code for m in self.methods if m.bold}        # 太字対象 code

    @property
    def method_min_n(self) -> dict[str, int]:
        # code → 成立する最小作業者数（縮退判定）
        return {m.code: m.min_n for m in self.methods}

    @property
    def training_label(self) -> dict[str, str]:
        return {t.name: t.label for t in self.trainings}       # 仕立て名 → 表示名

    @property
    def training_display(self) -> list[str]:
        return [t.name for t in self.trainings]                # 仕立ての表示順

    @property
    def spatial_cells_resolved(self) -> list[SpatialCell]:
        """detail.spatial の宣言を (cond,training,method) セルへ展開する（空間/タイムライン図の対象）。

        方式は `method_order`（report.yaml の方式カタログ＝単一ソース）から導く＝図側で方式名をベタ書きしない。
        spatial_methods 未指定なら従来の spatial_cells をそのまま使う（後方互換）。指定時は
        method_order|リストを dist_conds × dist_trainings へ展開し、明示 spatial_cells を和集合で温存（重複除去）。
        """
        d = self.detail
        if d is None:
            return []
        if d.spatial_methods is None:
            return list(d.spatial_cells)                       # 後方互換：明示リストのまま
        methods = self.method_order if d.spatial_methods == "all" else d.spatial_methods
        trainings = d.dist_trainings or self.training_display  # 仕立て＝dist を継承（無ければ表示順）
        derived = [SpatialCell(cond=c, training=t, method=m)
                   for c in d.dist_conds for t in trainings for m in methods]
        seen: set[tuple[str, str, str]] = set()
        out: list[SpatialCell] = []
        for sc in derived + list(d.spatial_cells):             # 明示代表を和集合で温存
            key = (sc.cond, sc.training, sc.method)
            if key not in seen:
                seen.add(key)
                out.append(sc)
        return out


_PARAMS = Path(__file__).resolve().parents[2] / "params"
_DEFAULT_EXP = "exp001"     # module 既定（全 exp 同一＝byte 中立／本番 run は per-exp 名を明示）


def load_report_spec(name: str = _DEFAULT_EXP) -> ReportSpec:
    """params/<name>/report.yaml（指標/図カタログ）を読み込み、型・必須・未知キー・重複キーを検証して返す。"""
    return ReportSpec(**load_yaml(_PARAMS / name / "report.yaml"))


# ===== ReportSpec に従う要約整形（純粋・IO なし。ファイル書き込みは experiment.results）=====
def _metric_value(metrics: Metrics, record: RunRecord, source: str) -> float:
    """source（Metrics 属性 or "design.X"）から値を取り出す。設計値だけは生レコード由来。"""
    if source.startswith("design."):
        return record.design[source.split(".", 1)[1]]
    return getattr(metrics, source)


def summary_row(record: RunRecord, metrics: Metrics, spec: ReportSpec) -> dict:
    """report.yaml の metrics 宣言から要約 1 行を生成する（手書きキー一覧を持たない＝単一ソース）。

    各値 = `source`（既定=key）の値 / `scale`（既定 1=変換なしで int も保持）。識別子は record、
    指標値は metrics、設計値は record.design。単位変換（秒→時/分）は report.yaml の scale が一元管理。
    """
    out: dict = {
        "cond": record.cond,
        "training": record.training,
        "method": record.method
    }
    for m in spec.metrics:
        v = _metric_value(metrics, record, m.source or m.key)
        out[m.key] = v if m.scale == 1.0 else v / m.scale
    return out


def summary_frame(records: list[RunRecord], spec: ReportSpec) -> pd.DataFrame:
    """要約表（report.yaml の全指標列）の DataFrame。"""
    return pd.DataFrame([summary_row(r, Metrics.from_record(r), spec) for r in records])


def crate_frame(results: list[RunRecord]) -> pd.DataFrame:
    """箱別の生データ（cond/training/method ＋ CrateRow 全項目）。"""
    rows = [
        {
            "cond": r.cond,
            "training": r.training,
            "method": r.method,
            **asdict(c)
        } for r in results for c in r.crates
    ]
    return pd.DataFrame(rows)


def robot_frame(results: list[RunRecord]) -> pd.DataFrame:
    """ロボ別の生データ（cond/training/method ＋ busy/loaded/distance/n_served）。"""
    rows = [
        {
            "cond": r.cond,
            "training": r.training,
            "method": r.method,
            "robot_id": rb.rid,
            "busy": rb.busy,
            "loaded": rb.loaded,
            "distance": rb.distance,
            "n_served": rb.n_served}
        for r in results for rb in r.robots
    ]
    return pd.DataFrame(rows)


def summary_text(df: pd.DataFrame, spec: ReportSpec) -> str:
    """report.yaml の metrics の順・桁で要約表を整形（label を見出しに。display:false は除く）。"""
    show = df[["cond", "training", "method"]].copy()
    for m in spec.metrics:
        if not m.display:
            continue
        show[m.label] = df[m.key].map(lambda v, p=m.precision: f"{v:,.{p}f}")
    return show.to_string(index=False)
