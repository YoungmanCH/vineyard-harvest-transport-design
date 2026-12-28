"""満杯と運搬要求(call)の分離（request_delay）の TDD テスト。

設計は 11_review_and_plan.md §2.2。要点:
- request_delay=0（既定）は満杯と同時に call＝従来挙動（byte 一致の baseline）。
- request_delay=D>0 は満杯から D 秒後に call。`SimState.requested` で is_pending を gate するので、
  **呼出前にはどのロボも配車されない**（早取り防止）。よってロボ交換した全箱の待ち ≥ D が厳密に成立。
"""
import pytest

from tests._world import SPEC
from tests._physics import REQUEST_DELAY
from tests._world import CONDITIONS
from src.dispatchers import get_dispatcher
from src.sim import Simulator
from src.analysis.metrics import Metrics


def _params_with_request_delay(d: float):
    """SPEC を複製し picker.request_delay=d にした params（DI で注入＝global monkeypatch しない）。"""
    return SPEC.model_copy(update={"picker": SPEC.picker.model_copy(update={"request_delay": d})})


def test_default_request_delay_is_zero():
    """既定の request_delay は 0（満杯＝即時 call・従来挙動）。"""
    assert REQUEST_DELAY == 0.0


def test_request_delay_zero_matches_b1_baseline():
    """request_delay=0 は baseline（C1 fifo Eff=0.8754…）と一致＝呼出ラグ無しで値不変。"""
    m = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run())
    assert m.Eff == pytest.approx(0.8754129861568126)


def test_request_delay_gates_dispatch():
    """request_delay=D なら、ロボが交換した全箱の待ち ≥ D（呼出前に配車されない厳密ゲート）。

    待ち wait = 交換開始 − 満杯時刻。call は満杯+D、ロボはその後に出発・移動・交換するので
    wait ≥ D が成立しなければ「呼出前にロボが拾った」＝ゲートの破れ。request_delay は params 注入。
    """
    D = 300.0
    r = Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), _params_with_request_delay(D)).run()
    served = [c for c in r.crates if c.exchange > 0.0]      # ロボ交換した箱
    assert served, "ロボ交換が1件も無い（前提崩れ）"
    for c in served:
        assert c.wait >= D - 1e-9, f"box(picker={c.picker_id}) wait={c.wait} < {D}（呼出前に配車された）"


def test_request_delay_increases_wait_and_lowers_eff():
    """request_delay>0 は呼出ラグぶん待ちを増やし Eff を下げる（遅延が結果に効く）。params 注入で検証。"""
    base = Metrics.from_record(Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), SPEC).run())  # delay=0
    delayed = Metrics.from_record(
        Simulator(CONDITIONS["C1"], get_dispatcher("fifo"), _params_with_request_delay(300.0)).run())
    assert delayed.mean_wait > base.mean_wait
    assert delayed.Eff < base.Eff
