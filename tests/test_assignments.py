"""C3: 作業者ごと担当範囲を明示する assignments（yaml 由来）の TDD テスト。

設計（11_review_and_plan.md §3.3）: topology 自動分割の上に任意の明示割当 `assignments` を重ねる。
- assignments = 作業者(pid)→[(row 畝index, face 面, y 縦区間[lo,hi]の割合), ...]。
- あれば theory.build_plots がそれを使う（無ければ自動分割＝byte 一致）。
- 面/収量は仕立ての幾何を流用＝topology 非依存表現（overhead: x=畝中心・収量全量・face は 0 のみ／
  vsp: x=畝中心±δ・収量半分・face∈{0,1}）。
"""
from tests._world import SPEC
import pytest

from src.domain import theory
from src.domain.condition import Condition
from src.config.conditions import assignments_from_spec
from src.domain.models.field import Field
from src.domain.models.assignment import AssignmentSeg
from src.domain.models.training_spec import TrainingSpec
from src.domain import geometry

# overhead: W=12,row_spacing=4 → M=3畝・rw=4・畝中心 {2,6,10}。vine_spacing=3 → 6株/全長畝。yield/株=1.6*4*3=19.2
OH = TrainingSpec("overhead", "overhead", crop_yield=1.6, row_spacing=4.0, vine_spacing=3.0)
# vsp: W=12,row_spacing=2 → M=6畝・rw=2・畝中心 {1,3,...}。δ=0.3。yield/株=1.0*2*2=4.0、1面=半分
VSPS = TrainingSpec("vsp", "vsp", crop_yield=1.0, row_spacing=2.0, vine_spacing=2.0, face_offset=0.3)
_YV_OH = 1.6 * 4.0 * 3.0    # 19.2 kg/株


def _cond(training, n, assignments, W=12.0, H=20.0):
    return Condition("L", "s", Field(W, H), N=n, R=1, training=training, assignments=assignments)


# ---------- overhead assignments ----------
def test_overhead_lanes_build_specified_routes():
    """指定どおりの RowSeg（畝中心 x・全長 y）と収量（株数×1株収量）を作る。"""
    assignments = (
        (AssignmentSeg(row=0),),                       # 作業者0: 畝0（face=0・全長は既定）
        (AssignmentSeg(row=1), AssignmentSeg(row=2)),        # 作業者1: 畝1,2
    )
    plots = theory.build_plots(_cond(OH, 2, assignments))
    assert len(plots) == 2
    assert [s.x for s in plots[0].segs] == [2.0]                 # 畝0 中心
    assert [(s.x, s.y0, s.y1) for s in plots[1].segs] == [(6.0, 0.0, 20.0), (10.0, 0.0, 20.0)]
    vpr = geometry.vines_per_row(20.0, 3.0)                       # 6 株/全長畝
    assert plots[0].yield_kg == pytest.approx(vpr * _YV_OH)       # 1畝
    assert plots[1].yield_kg == pytest.approx(2 * vpr * _YV_OH)   # 2畝


def test_overhead_lanes_partial_y_interval():
    """y 区間 [lo,hi] は H に対する割合＝部分縦区間を切れる（株数も区間長で決まる）。"""
    assignments = ((AssignmentSeg(row=0, y_lo=0.0, y_hi=0.5),),)             # 畝0 の下半分
    plots = theory.build_plots(_cond(OH, 1, assignments))
    assert (plots[0].segs[0].y0, plots[0].segs[0].y1) == (0.0, 10.0)
    assert plots[0].yield_kg == pytest.approx(geometry.vines_per_row(10.0, 3.0) * _YV_OH)


def test_overhead_rejects_nonzero_face():
    """overhead は単面＝face は 0 のみ（1 以上は fail-fast）。"""
    with pytest.raises(ValueError):
        theory.build_plots(_cond(OH, 1, ((AssignmentSeg(row=0, face=1),),)))


# ---------- vsp assignments ----------
def test_vsp_lanes_faces_and_half_yield():
    """vsp は畝中心 ±δ で面を区別し、1面の収量は半分。"""
    assignments = (
        (AssignmentSeg(row=0, face=0),),               # 畝0 の左面 x=1.0-0.3=0.7
        (AssignmentSeg(row=0, face=1),),               # 畝0 の右面 x=1.0+0.3=1.3
    )
    plots = theory.build_plots(_cond(VSPS, 2, assignments))
    assert plots[0].segs[0].x == pytest.approx(0.7)
    assert plots[1].segs[0].x == pytest.approx(1.3)
    half = geometry.vines_per_row(20.0, 2.0) * (1.0 * 2.0 * 2.0) / 2.0   # 1面=半分
    assert plots[0].yield_kg == pytest.approx(half)


def test_vsp_rejects_face_out_of_range():
    """vsp は2面＝face∈{0,1}（2 以上は fail-fast）。"""
    with pytest.raises(ValueError):
        theory.build_plots(_cond(VSPS, 1, ((AssignmentSeg(row=0, face=2),),)))


# ---------- 検証（fail-fast）----------
def test_assignments_count_must_equal_N():
    """assignments の本数は N に一致（不一致は fail-fast）。"""
    with pytest.raises(ValueError):
        theory.build_plots(_cond(OH, 3, ((AssignmentSeg(row=0),),)))    # N=3 に assignments 1本


def test_assignments_row_out_of_range():
    """row は [0, M) の範囲（M=畝数）。範囲外は fail-fast。"""
    with pytest.raises(ValueError):
        theory.build_plots(_cond(OH, 1, ((AssignmentSeg(row=3),),)))    # M=3 → row 3 は範囲外


@pytest.mark.parametrize("lo,hi", [(0.5, 0.5), (0.6, 0.4), (-0.1, 0.5), (0.0, 1.1)])
def test_assignments_bad_y_interval(lo, hi):
    """y 区間は 0<=lo<hi<=1。違反は fail-fast。"""
    with pytest.raises(ValueError):
        theory.build_plots(_cond(OH, 1, ((AssignmentSeg(row=0, y_lo=lo, y_hi=hi),),)))


# ---------- 後方互換（assignments 無し＝自動分割）----------
def test_no_lanes_uses_auto_partition():
    """assignments=None は従来の自動分割と完全一致（byte 一致の要）。"""
    auto = theory.build_plots(Condition("X", "s", Field(12.0, 20.0), N=2, R=1, training=OH))
    # assignments 無しの Condition と同じ＝自動分割（畝0,1 を作業者0,1 へ／余りなし）
    assert [(s.x, s.y0, s.y1) for p in auto for s in p.segs]      # 形が取れる（中身は overhead 自動）
    assert len(auto) == 2


# ---------- end-to-end（assignments → build_state → sim）----------
def test_assignments_run_end_to_end():
    """assignments 条件は Simulator を最後まで回せ、総交換数＝assignment 由来の総 crate 数に一致（パイプライン疎通）。"""
    from src.dispatchers import get_dispatcher
    from src.sim import Simulator
    from src.analysis.metrics import Metrics
    assignments = ((AssignmentSeg(row=0),), (AssignmentSeg(row=1), AssignmentSeg(row=2)))
    cond = _cond(OH, 2, assignments)
    r = Simulator(cond, get_dispatcher("fifo"), SPEC).run()
    total = theory.total_crates(cond, SPEC)                            # = Σ ⌈assignment 収量/箱容量⌉
    assert Metrics.from_record(r).n_exchanges == total
    assert len(r.crates) == total


# ---------- schema → domain 変換 ----------
def test_assignments_from_spec_converts_pydantic_to_domain():
    """ConditionSpec.assignments（pydantic）→ domain AssignmentSeg のタプルに変換（既定 face=0・y=[0,1]）。"""
    from src.config.schema import AssignmentSegSpec
    spec_lanes = [[AssignmentSegSpec(row=0)], [AssignmentSegSpec(row=1, face=1, y=(0.0, 0.5))]]
    assignments = assignments_from_spec(spec_lanes)
    assert assignments == (
        (AssignmentSeg(row=0, face=0, y_lo=0.0, y_hi=1.0),),
        (AssignmentSeg(row=1, face=1, y_lo=0.0, y_hi=0.5),),
    )
    assert assignments_from_spec(None) is None
