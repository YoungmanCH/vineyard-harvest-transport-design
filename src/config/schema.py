"""設定スキーマ（pydantic による型・範囲・必須・未知キーの宣言的検証）。

「形」の定義のみを担う。読み込み・検証は loader.py（setup.yaml）／analysis.report（report.yaml）。
各実験 params/<exp>/setup.yaml は世界（ExperimentSpec）＋実験ノブ（Exp00NConfig）を多重継承で統合した
Exp00NSetup として読む（loader.SETUP_SCHEMAS）。方式/仕立ての表示語彙は report.yaml に同居。
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field as PField, model_validator

from ..domain import stacking                # cea20: 積める段と箱の数（回す前の検査）
from ..domain.models.robot import RobotStatus


class _Strict(BaseModel):
    # extra="forbid": 未知キー禁止。allow_inf_nan=False: 全 float で inf/nan を弾く（>0 をすり抜ける不正値）。
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class OutputFormats(_Strict):
    """どの成果物を出力するかの ON/OFF（実験の振る舞い＝各 params/<exp>/setup.yaml が持つ）。

    旧: 共有 report.yaml にあり再生成のたびグローバル反転＝事故源だった（計画書 §7.E）。実験別に分離。
    """
    raw_csv: bool = True          # 箱別・ロボ別の生 CSV（crates.csv / robots.csv）
    summary_csv: bool = True      # 全指標の要約 CSV（summary.csv）
    summary_txt: bool = True      # 人が読む整形テキスト（summary.txt）
    figures_png: bool = True      # 図（PNG）
    meta_json: bool = True        # 再現性メタ（meta.json）
    trace: bool = False           # 2D 可視化用トレース→viz gif（既定 OFF・viz 生成時のみ on）
    tables: bool = False          # ノート md の §4/§3 数値表を再生成（既定 OFF・md 更新時のみ on）
    ci_csv: bool = False          # CRN ペア差 95% CI の ci_rt.csv（doc07 §5。既定 OFF＝他 exp は不変）


# ===== 方式・仕立ての表示語彙カタログ（各 report.yaml に同居・旧 params/methods.yaml）=====
# ReportSpec.methods / .trainings の要素型。run_* は report spec 経由で参照する（loader 由来の global は無い）。
class MethodEntry(_Strict):
    code: str                                 # 内部名（dispatcher 登録名）
    label: str                                # 日本語表示名（表で使う）
    bold: bool = True                         # 各表で最良値を太字にする対象か（機構が別の方式は false）

    # この方式が成立する最小作業者数（round_robin は N=1 で縮退＝2）
    min_n: int = PField(default=1, ge=1)


class TrainingLabel(_Strict):
    name: str                                 # 内部名（overhead/vsp）
    label: str                                # 出力での区別表示名


class RobotOverride(_Strict):
    """個体別 override。指定した項目だけ既定スカラを上書き（None=既定のまま）。"""
    speed: float | None = PField(default=None, gt=0)           # m/s
    exchange_time: float | None = PField(default=None, ge=0)   # s
    unload_time: float | None = PField(default=None, ge=0)     # s


class RobotParams(_Strict):
    speed: float = PField(gt=0)              # m/s
    exchange_time: float = PField(ge=0)      # s
    unload_time: float = PField(ge=0)        # s
    pickup_radius: float = PField(default=0.0, ge=0)   # m  人手前で停止する距離（0=完全一致＝従来挙動）
    bin_capacity: int = PField(default=1, ge=1)        # 箱  1 巡回で積める箱数 κ（1=従来＝byte 一致・cea02）
    # s/箱  拠点で 1 箱ごとにかかる降ろす時間（cea02 (E)）。降ろす時間 = unload_time + 箱数 × この値。既定 0＝従来
    unload_time_per_crate: float = PField(default=0.0, ge=0)
    # s/箱  畝に置かれた箱を 1 箱積む時間（cea07）。置き運用の方式（ground_oldest）だけが読む。既定 0
    ground_load_time: float = PField(default=0.0, ge=0)
    # 台  遠隔操作で 1 人が受け持つ台の数（cea16-2）。1 = 1 人 1 台（同じ速さの自律と同じ動き＝従来）。2 = 1 人 2 台で、
    #     同時に走らせるのは 1 台（sim_rt.remote）
    per_operator: int = PField(default=1, ge=1, le=2)
    # s  1 人 2 台で、走らせる台を替える時の切り替えの秒（cea16-2）。per_operator = 2 だけが読む。既定 0
    switch_time: float = PField(default=0.0, ge=0)
    initial_status: RobotStatus              # 生成時の初期状態（factory が使用）

    # rid→個体別上書き（既定は空＝全機一律）
    overrides: dict[int, RobotOverride] = PField(default_factory=dict)


class PickerOverride(_Strict):
    """個体別 override。指定した項目だけ既定スカラを上書き（None=既定のまま）。"""
    request_delay: float | None = PField(default=None, ge=0)     # s
    self_unload_time: float | None = PField(default=None, ge=0)  # s


class HelpParams(_Strict):
    """終盤の手伝い（cea12。計画 CEA/experiments/projects/12-help-harvest/plan.md）。既定は手伝いなし＝従来と同じ。

    自分の単位（棚は畝・垣根は面）を摘み終え、誰も取っていない単位も無い人が、1 人で摘み切る時間がいちばん長い人の
    残りを、残りの末尾から相手の方へ摘む。2 人が同時に終わる所で列を分ける（sim_rt.helping）。
    下の 3 つの下限は仮の値（現場で測っていない）。
    """
    enabled: bool = False
    min_share_kg: float = PField(default=0.5, gt=0)       # kg  これより小さい取り分では手伝わない（1 房の目安）
    min_share_vines: float = PField(default=1.0, ge=0)    # 本  取り分の下限（株の本数。垣根は 1 面の分。0 は見ない）
    min_pick_to_walk: float = PField(default=1.0, ge=0)   # -   取り分を摘む時間 ÷ そこまで歩く時間の下限（0 は見ない）


class HandcartParams(_Strict):
    """手押し運搬車（cea18。計画 CEA/experiments/projects/18-handcart/plan.md）。既定は使わない＝従来と同じ。

    作業者を team_size 人の組に分け、組ごとに運搬車を 1 台持たせる。摘んだ房は、運搬車に載せた crates 個の箱へ直接
    入れ、全部満杯になったら、組の先頭の人が拠点まで押して行く（sim_rt.handcart）。配車は handcart と一緒に使う。
    """
    enabled: bool = False
    team_size: int = PField(default=1, ge=1, le=3)          # 人  1 台を使う組の人数（人数を割り切ること）
    crates: int = PField(default=1, ge=1)                   # 箱  1 台に載せる箱の数
    swap_time: float = PField(default=0.0, ge=0)            # s   拠点で、満杯の 1 箱を降ろして空箱を 1 つ積む時間
    # m/s  拠点との往復で、押して歩く速さの平均（空でも満杯でも同じ）。書かなければ、歩く速さ walk_speed_mean
    push_speed_mean: float | None = PField(default=None, gt=0)
    push_speed_cv: float = PField(default=0.0, ge=0)        # -   押して歩く速さの、押す人ごとの変動係数（0 = 全員同じ）
    width: float | None = PField(default=None, gt=0)        # m   全幅（cea15 F26-1。混雑の世界だけが読む。そこでは必ず書く）


class PickerParams(_Strict):
    harvest_rate: float = PField(gt=0)       # crates/h（既定では房の間を歩く時間を含む。下の rate_includes_walk）

    # 改訂 2 ①: p̂ が房の間を歩く時間を含む箱/h か（文献の箱/h は含む）。True なら 1 箱の時間 3600/p̂ から、
    #   rate_walk_ref の速さで房の間を歩く時間を引いた残りで摘む（sim_rt.kinematics.pick_rate_net）。
    #   歩く時間を除いて測った p̂ を使うときは False（a07eac1 までと同じ意味）
    rate_includes_walk: bool = True
    # 改訂 2 ①: p̂ を測った人の歩く速さ [m/s]。書かなければ、この setup の walk_speed_mean（基準の作業者）
    rate_walk_ref: float | None = PField(default=None, gt=0)

    # m/s   満杯運搬時の作業者間平均歩行速度（reject/self_transport 用）
    walk_speed_mean: float = PField(gt=0)
    walk_speed_cv: float = PField(ge=0)      # —     作業者間の変動係数（個人差。0=全員同一）
    # 満杯クレート運搬時の歩行減速係数（実速度 = walk_speed_mean × factor）。
    # 1.0=減速なし（既定・空身と同速）。<1 で「重い箱を担ぐと遅い」を表す（doc31 F1）。
    carry_speed_factor: float = PField(default=1.0, gt=0.0, le=1.0)

    # s     作業者が拠点で満杯箱を置く時間（reject/self_transport 用）
    self_unload_time: float = PField(ge=0)

    # s  満杯→運搬要求(call)までの遅れ（0=即時。Peng は FR≈0.7 で満杯前に呼ぶ）
    request_delay: float = PField(default=0.0, ge=0)

    # s  満杯の箱をその場に置いて空箱を取る時間（cea07）。置き運用の方式（ground_oldest）だけが読む。既定 0
    drop_time: float = PField(default=0.0, ge=0)
    # 箱  自分で運ぶ時に、1 回に持つ箱の数（cea15 F18）。既定 1 = 従来。2 は、満杯の 1 箱を手元に置いて次の箱を摘み、
    #     2 箱めが満杯になったら（または摘む物が無くなったら）、まとめて拠点へ運ぶ
    self_carry_crates: int = PField(default=1, ge=1, le=2)

    # 終盤の手伝い（cea12）。書かなければ手伝いなし＝従来
    help: HelpParams = PField(default_factory=HelpParams)

    # 手押し運搬車（cea18）。書かなければ使わない＝従来
    handcart: HandcartParams = PField(default_factory=HandcartParams)

    # pid→個体別上書き（既定は空＝全員一律）
    overrides: dict[int, PickerOverride] = PField(default_factory=dict)

    @model_validator(mode="after")
    def _fill_rate_walk_ref(self) -> "PickerParams":
        """改訂 2 ①: rate_walk_ref を書かなければ、読んだときの walk_speed_mean（基準の作業者）にする。"""
        if self.rate_walk_ref is None:
            self.rate_walk_ref = self.walk_speed_mean
        return self


class CrateParams(_Strict):
    capacity: float = PField(gt=0)           # kg/crate


class CanopySchema(_Strict):
    """樹冠（1樹の果房が実る領域）。width=畝直交(x)リーチ・length=畝沿い(y)の広がり[m]。"""
    width: float = PField(gt=0)
    length: float = PField(gt=0)
    one_pass_width: float = PField(default=1.0, gt=0)   # F12: m  1 回の通過で両側を摘める幅（仮定値）。幅がこれ以下なら房は 1 列


class TrainingSpecSchema(_Strict):
    """仕立て（training system）の入力スキーマ。params/training/*.yaml を検証する。

    形（収量・植栽間隔）だけを持つ。収穫トポロジの実装は domain/training の registry が
    topology 名で解決する（schema は名前を文字列で受けるだけ＝topology 追加で schema 不変）。
    """
    name: str

    # 収穫トポロジ（overhead | vsp …）→ domain/training が解決
    topology: str
    crop_yield: float = PField(gt=0)         # kg/m^2  反収
    row_spacing: float = PField(gt=0)        # m  列間 → 畝数 M = floor(W/列間)
    vine_spacing: float = PField(gt=0)       # m  株間 → 1畝の株数 = floor(H/株間)

    # m  δ（VSP の面オフセット＝樹冠半厚み。overhead は未設定=None）
    face_offset: float | None = PField(default=None, gt=0)
    # 棚の下を横切れる圃場か（cea02。既定 false＝従来）。true の棚では、人もロボットも畝の途中で隣の畝へ直行する
    robot_cross_rows: bool = False

    # 圃場ビルド: 果房配置・支柱。DES/legacy 実験(exp001-003)は未設定=None で後方互換。
    canopy: CanopySchema | None = None       # 果房が実る領域（仕立てごと）
    bunch_mass: float | None = PField(default=None, gt=0)   # kg  1果房平均質量
    # F12: 摘む速さを合わせる基準の仕立ての名前（同じ training/ の中）。書かなければ、この仕立ての圃場で合わせる＝従来
    rate_ref: str | None = None
    source: str = ""                         # 出典（再現性メタ）


class AssignmentSegSpec(_Strict):
    """明示担当範囲 assignment の 1 区間。畝 row・面 face・縦区間 y=[lo,hi]（H に対する割合）。"""
    # 畝 index（範囲 row<M の検証は仕立ての幾何が要るので domain 側）
    row: int = PField(ge=0)

    # 面 index（overhead=0 のみ／vsp=0|1。範囲検証は domain 側）
    face: int = PField(default=0, ge=0)

    # 縦区間 [lo, hi]（割合・0<=lo<hi<=1 は domain 側で検証）
    y: tuple[float, float] = PField(default=(0.0, 1.0))


class ConditionSpec(_Strict):
    name: str
    scale: str
    width: float = PField(gt=0)              # m
    length: float = PField(gt=0)             # m
    pickers: int = PField(ge=1)              # 人
    robots: int = PField(ge=1)               # 台
    # 畝を途中で区切る横断用の通路（cea03b）。間隔を書かなければ通路なし＝従来。幅は、果房を実らせない帯の幅
    aisle_spacing: float | None = PField(default=None, gt=0)   # m  通路の間隔（畝をこの長さに近い区画に等分する）
    aisle_width: float = PField(default=0.0, ge=0)             # m  通路の幅（間隔を書いた時だけ使う）
    # 拠点の置き方（cea10）。書かなければ隅に固定＝従来。subblock は畝の帯ごと、row_end は作業中の畝の前、
    #   fixed は動かさない（cea11。depot_line: aisle と一緒に書く）
    depot_placement: Literal["subblock", "row_end", "fixed"] | None = None
    depot_block_area: float | None = PField(default=None, gt=0)   # m^2  subblock の 1 区画の面積の目安（subblock の時だけ書く）
    # 拠点を置く線（cea11）。書かなければ手前の枕地（headland）。aisle は横断用の通路の上（aisle_spacing が要る）
    depot_line: Literal["headland", "aisle"] | None = None
    # その年の実の付き方（cea19）。書かなければ、全部の房を 1 回で摘む＝従来。被害と回分けは一緒に書かない
    crop_loss: float = PField(default=0.0, ge=0, lt=1)       # 被害で失う房の割合（区画全体）
    crop_row_spread: float = PField(default=0.0, ge=0)       # 畝ごとの失いやすさのばらつき（倍率の対数の標準偏差）
    crop_vine_spread: float = PField(default=0.0, ge=0)      # 株ごとの失いやすさのばらつき（同上。垣根の左右の面は同じ株）
    crop_passes: int = PField(default=1, ge=1)               # 収穫を分ける回数（房を乱数で等分する）
    crop_pass: int = PField(default=1, ge=1)                 # 何回目の房を摘むか（1 から crop_passes まで）
    # 通れない所（cea21）。blocks_kind を書かなければ 0 か所。置き方は blocks_per_ha＋blocks_seed（乱数）か blocks_at（手で書く点）の片方
    blocks_kind: Literal["robot", "both", "split"] | None = None   # robot = ロボットだけ通れない・both = 人もロボットも通れない・split = 通れて、単位だけ both と同じ所で分ける
    blocks_per_ha: float | None = PField(default=None, gt=0)  # 1 ha あたりの数（区画の数は四捨五入）
    blocks_seed: int | None = PField(default=None, ge=1)      # 置き方の種（1 以上）
    blocks_at: list[tuple[int, float]] | None = None          # 手で書く点 [[lane の番号, y [m]], …]

    # 仕立て(training)は条件と直交＝条件には持たせない。比較軸は setup.yaml の `trainings` リスト。
    # 任意の明示担当範囲（pid→区間列）。無ければ自動分割
    assignments: list[list[AssignmentSegSpec]] | None = None


class DispatchParams(_Strict):
    # 滞留考慮型のコスト travel − w·dwell の w（1.0=等重み）
    wait_aware_dwell_weight: float = PField(ge=0)
    # 自己運搬ゲートの見積り（既定 legacy＝従来式＝byte 一致／rollout＝実位置で先読み・cea02）
    gate_estimate: Literal["legacy", "rollout"] = "legacy"
    # 予測型の満杯の人の配車順（cea02 (D)）: pid（既定。会議版と 01 の順）| fifo（満杯になった順。満杯の人へ
    #   向かっているロボットを付け替えない）| nearest（cea15 F14: 走る秒が小さい組から）| wait_aware（cea15 F14:
    #   走る秒 − wait_aware_dwell_weight × その箱で待った秒 が小さい組から）。置き運用の箱を当てる順も、この値で決まる
    full_order: Literal["pid", "fifo", "nearest", "wait_aware"] = "pid"
    # 予測型が満杯前の人へロボットを出す決まり（cea15）: legacy（既定。会議版と 01。拠点からその人の今の場所までの
    #   走る時間で出る期限を決め、今いる場所を追う）| path（満杯の時刻と場所を、畝の変わり目の歩きまで入れて見込み、
    #   ロボットの今の場所からその場所までの走る時間で出す。出たロボットは、満杯で待つ人に回す時のほかは付け替えない）
    early: Literal["legacy", "path"] = "legacy"
    # cea15 F19（15-9）: 次の箱が最後の端数の箱なら、その箱に間に合うように 2 台めを先に出すか（既定 false。
    #   書かなければ今までと同じ）。early: path と一緒に使う。計画 CEA/experiments/projects/15-sim-fixes/F19-second-robot.md
    second_robot: bool = False

    @model_validator(mode="after")
    def _early_needs_fifo(self) -> "DispatchParams":
        if self.early == "path" and self.full_order == "pid":
            raise ValueError("dispatch.early: path は、full_order: fifo・nearest・wait_aware と一緒に使う")
        if self.early != "path" and self.full_order in ("nearest", "wait_aware"):   # cea15 F14
            raise ValueError("dispatch.full_order: nearest・wait_aware は、early: path と一緒に使う")
        if self.second_robot and self.early != "path":                          # cea15 F19
            raise ValueError("dispatch.second_robot は、early: path と一緒に使う")
        return self


class BreaksParams(_Strict):
    enabled: bool = False                    # 固定休憩を使うか（既定 OFF）
    work_block: float = PField(gt=0)         # s 連続作業の長さ
    break_dur: float = PField(ge=0)          # s 休止（昼休み）の長さ


# ---- 混雑（15-4。計画 15-sim-fixes/F9-passing-congestion.md §2.1・§5.1）: 1 試行の世界が持つ traffic: ----
class VehicleBody(_Strict):
    """機体の外形（(w6)。実在する運搬の機体の資料の値を書く）。"""
    width: float = PField(gt=0)                    # m  全幅 w
    length: float = PField(gt=0)                   # m  全長 L
    turn: Literal["in_place", "radius"]            # 回り方: その場で回る・半径を持って回る
    turn_radius: float | None = PField(default=None, gt=0)   # m  turn: radius の時だけ書く

    @model_validator(mode="after")
    def _radius_goes_with_turn(self) -> "VehicleBody":
        if (self.turn == "radius") != (self.turn_radius is not None):
            raise ValueError("vehicle.turn_radius は、turn: radius の時に、その時だけ書く")
        return self


class CrateSize(_Strict):
    """箱の外寸（地面の箱の外側の端は、短い辺 width。(w3)）。"""
    length: float = PField(gt=0)                   # m  長い辺（畝に沿わせて置く）
    width: float = PField(gt=0)                    # m  短い辺
    height: float = PField(gt=0)                   # m

    @model_validator(mode="after")
    def _long_side_first(self) -> "CrateSize":
        if self.length < self.width:
            raise ValueError(f"箱の length は width 以上: {self.length} < {self.width}")
        return self


class PersonSpace(_Strict):
    """人の幅と、よける 1 回の時間（(w3)(h3)）。"""
    work_width: float = PField(gt=0)               # m  摘む人の幅
    yield_width: float = PField(gt=0)              # m  樹冠に寄った人の幅
    yield_time: float = PField(ge=0)               # s  よけて手が止まる時間

    @model_validator(mode="after")
    def _yielded_is_narrower(self) -> "PersonSpace":
        if self.yield_width > self.work_width:
            raise ValueError(
                f"person.yield_width は work_width 以下: {self.yield_width} > {self.work_width}")
        return self


class TrafficCommon(_Strict):
    """機体・箱によらない混雑の値（実験の passing.common と、traffic: の共通の部分）。"""
    person: PersonSpace
    side_margin: float = PField(ge=0)              # m  畝の中心線から機体まで
    pass_gap: float = PField(ge=0)                 # m  すれ違う 2 台の間
    person_gap: float = PField(ge=0)               # m  人・地面の箱から機体まで
    headland_width: float = PField(gt=0)           # m  枕地の幅
    depot_spots: int = PField(ge=1)                # 台  拠点で同時に降ろせる台数
    person_time_weight: float = PField(ge=0)       # -   人の 1 秒を、台の何秒と数えるか


class TrafficParams(TrafficCommon):
    """1 試行の世界の混雑の設定（traffic:）。書かなければ、混雑なし＝土台と同じ動き（(k1)）。"""
    vehicle: VehicleBody
    crate: CrateSize


class HaulParams(_Strict):
    """14（乗り物で運ぶ・計画 CEA/experiments/projects/14-cart-transport/plan.md）の 1 試行の値。書かなければ 14 の動きは無い。"""
    part: Literal["A", "B", "C"]                   # A 運搬車を置き場で待たせる・B 乗り物を摘む人の後ろへ・C ゴンドラ
    reposition_m: float = PField(gt=0)             # m  止める位置・置き場を移すきっかけ（§2.4・§2.5）
    cross_time: float = PField(ge=0)               # s  垣根 1 枚越しに渡す時間（§2.7）
    stack_height: float | None = PField(default=None, gt=0)   # m  箱を積んだ高さ（荷台の高さ + 箱の高さ × 段の数。§2.10）。荷台の高さが無い機体は無し（棚を通れない）
    clearance: float = PField(gt=0)                # m  棚の下の房の下の空き（§2.10）


# ---- 世界モデル（各 setup.yaml の基底＝Exp00NSetup が継承）----
class ExperimentSpec(_Strict):
    """世界モデル（physics・条件・dispatch・breaks・trainings）。各 Exp00NSetup の基底。PhysicsParams を満たす。"""
    robot: RobotParams
    picker: PickerParams
    crate: CrateParams
    traffic: TrafficParams | None = None           # 15-4: 混雑。無ければ乗り物に幅を持たせない
    haul: HaulParams | None = None                 # 14: 乗り物で運ぶ。無ければ土台と同じ動き
    conditions: list[ConditionSpec] = PField(min_length=1)

    # 比較する仕立て名（条件と直交・全て実行）。先頭=replay/単独実行の既定
    trainings: list[str] = PField(default=["overhead"], min_length=1)
    dispatch: DispatchParams
    breaks: BreaksParams

    @model_validator(mode="after")
    def _check_cross_field(self) -> "ExperimentSpec":
        """フィールドをまたぐ矛盾を弾く（単一フィールドの範囲は各 PField が担当・doc30）。"""
        for c in self.conditions:
            if self.robot.pickup_radius >= min(c.width, c.length):
                raise ValueError(
                    f"robot.pickup_radius={self.robot.pickup_radius} は条件 {c.name} の圃場"
                    f"（{c.width}×{c.length}）以上です。ロボがピッカーに近づけません。"
                )
        return self


class VizCellSpec(_Strict):
    """2D viz を生成する 1 セル（7.D: 代表セルの選択を config で宣言・スクリプトに直書きしない）。

    field=背景条件名（幾何/仕立て）。N/R を指定すると同幾何・同仕立ての動的条件を合成（exp003 の N×R 探索点）。
    """
    field: str
    method: str
    u: float = PField(default=0.0, ge=0)
    seed: int = PField(default=0, ge=0)
    N: int | None = PField(default=None, ge=1)
    R: int | None = PField(default=None, ge=1)
    label: str = ""
    window: tuple[float, float] | None = None   # 描く時間窓 [t0, t1]（None=全行程）


class VizSpec(_Strict):
    """gif 描画の既定（再生 fps・倍速・DES のフレーム数）。「どう出力/見せるか」なので report.yaml に同居。

    再生「倍速」＝実時間に対する再生速度（sim秒/実秒）。描画が触るのは速度/コマ数/fps のみ＝tick の実状態は不変。
    既定値で標準描画になる（report.yaml で上書き可。旧 viz_common.py の定数を config 化したもの）。
    """
    fps: int = PField(default=8, ge=1)                  # full gif の再生 fps
    full_speedup: float = PField(default=200.0, gt=0)   # 全行程 gif の再生倍速（×実時間・fps 固定で stride 導出）
    win_speedup: float = PField(default=8.0, gt=0)      # 窓 gif の再生倍速（×実時間・stride=1 で fps 導出）
    frames: int = PField(default=240, ge=1)             # DES viz（analysis.viz）の既定フレーム数
    # sim_rt 整理階層（<方式>/）の出力書式。変種ごとに gif/mp4 を report.yaml で選べる（拡張子＝書き手も決まる）。
    # 既定: full=mp4のみ（概観・スクラブ可・軽い）／win=mp4＋gif（細部・gif は md/issue 貼付用）。
    full_formats: tuple[Literal["gif", "mp4"], ...] = PField(default=("mp4",))
    win_formats: tuple[Literal["gif", "mp4"], ...] = PField(default=("mp4", "gif"))


class CellSpec(_Strict):
    """method_compare の代表セル（field × N × R）。全方式を並べるので method は持たない。"""
    field: str
    N: int = PField(ge=1)
    R: int = PField(ge=1)
    label: str = ""


class DesignFiguresSpec(_Strict):
    """設計空間 figures に渡す実験固有の選択（汎用作図 src/analysis/figures.design_space は値を持たない）。"""
    # rho/heatmap/R 断面で主役にする方式（既定 fifo & oracle）
    focus_methods: list[str] = PField(default_factory=list)

    # field→識別色（rho 散布の凡例色）
    field_colors: dict[str, str] = PField(default_factory=dict)

    # vs-N 図で field ごとに固定する R
    rfix: dict[str, int] = PField(default_factory=dict)

    # method_compare の代表セル
    compare_cells: list[CellSpec] = PField(default_factory=list)


# ---- 実験ノブ（各 setup.yaml に同居・Exp00NSetup へ多重継承で合流）----
# 仕立ての比較軸は基底 ExperimentSpec の `trainings`。ノブ側は仕立てを持たない。
class GridColSpec(_Strict):
    """条件×方式グリッド表（exp001 §4／gallery §2）の1列。表示値=生値/scale を precision 桁・任意で太字。"""
    label: str                                  # 表のヘッダ表示名
    col: str                                    # summary.csv の列名
    precision: int = PField(ge=0, default=3)

    # 表示値 = 生値 / scale（例 完了[h]=makespan/60）
    scale: float = PField(default=1.0, gt=0)
    comma: bool = False                         # 桁区切り

    # 太字判定（最良＝high:max/low:min）
    direction: Literal["high", "low", "none"] = "none"


class Exp001BlockSpec(_Strict):
    """§4 の grid 表 1 つ（説明見出し＋列群）。Eff 行列は方式×条件の特殊形でコード側。"""
    desc: str
    cols: list[GridColSpec] = PField(min_length=1)


class Exp001TablesSpec(_Strict):
    """exp001_vine.md §4 と gallery §2 の表仕様（手続きは src・データはここ）。"""
    # §4.1 Eff 行列の条件列見出し（例 "C1（30a, 3:1）"）
    eff_cond_labels: list[str] = PField(min_length=1)
    blocks: list[Exp001BlockSpec] = PField(min_length=1)
    gallery_cols: list[GridColSpec] = PField(min_length=1)

    # 条件名 → gallery §2 の見出し
    gallery_headings: dict[str, str] = PField(min_length=1)


class Exp001Config(_Strict):
    methods: list[str] = PField(min_length=1)

    # 成果物 ON/OFF（実験別）。出力「仕様」（tables/figures/labels）は report.yaml＝ReportSpec が単一ソース。
    output_formats: OutputFormats = PField(default_factory=OutputFormats)


class ColSpec(_Strict):
    """1 指標列の refill 仕様（YAML 駆動。表示値 = 生値/scale を precision 桁で整形）。"""
    col: str                                    # runs.csv の列名
    precision: int = PField(ge=0, default=3)    # 小数桁

    # 表示値 = 生値 / scale（例 完了[h]=makespan/3600）
    scale: float = PField(default=1.0, gt=0)
    comma: bool = False                         # 桁区切り

    # 太字判定（最良＝high:max / low:min）
    direction: Literal["high", "low", "none"] = "none"


class SnapshotSpec(_Strict):
    """u 断面表（行=(条件,方式) または 方式・列=指標）の refill 仕様。"""
    section: str                                 # 対象節の見出し接頭（"### 4.5 "）
    u: float = PField(ge=0)                      # 断面の u（通常 snapshot_u）
    cond_in_row: bool = True                     # 行頭が条件か（False=直前の **条件** マーカー）
    columns: list[ColSpec] = PField(min_length=1)   # 指標列（表の指標列順）


class TableDocSpec(_Strict):
    """1 ノートの表 refill 仕様（表は仕立てごとに2ブロック＝vsp/overhead で両方示す。run_exp002 参照）。"""
    path: str                                    # logs/ 配下のファイル名（exp002_vine.md）

    # 節見出し接頭 → 指標
    method_x_u: dict[str, ColSpec] = PField(default_factory=dict)
    snapshot: SnapshotSpec | None = None


class TablesSpec(_Strict):
    """method×u / snapshot 表を runs.csv の median で現値化する宣言（run の表ロジックをハードコードしない）。

    方式の表示名(jp2code)・太字対象(bold) は report.yaml のカタログが単一ソース（ここには持たない）。
    """
    docs: list[TableDocSpec] = PField(default_factory=list)


class Exp002Config(_Strict):
    u_levels: list[float] = PField(min_length=1)     # 速度CV の走査グリッド（u=0 は決定論）
    n_reps: int = PField(ge=1)                       # u>0 の反復数
    methods: list[str] = PField(min_length=1)

    # 成果物 ON/OFF（実験別）。出力「仕様」（snapshot_u/tables/figures）は report.yaml＝ReportSpec が単一ソース。
    output_formats: OutputFormats = PField(default_factory=OutputFormats)


class DesignSummarySpec(_Strict):
    """R* 表（design_summary.csv）の選択：どの方式 × どの N で R* を出すか。"""
    methods: list[str] = PField(min_length=1)
    n_values: list[int] = PField(min_length=1)
    slack: float = PField(default=0.05, ge=0)   # R* 閾値 = (1+slack)·飽和下限 + 1[s]


class SummaryCell(_Strict):
    """field_summary.csv の代表セル 1 つ。R は整数 or "R*"（fifo の r_star で解決）。"""
    field: str
    label: str
    N: int = PField(ge=1)
    R: int | str = 1            # 整数（固定）か "R*"（計算）


class SummaryCellsSpec(_Strict):
    """field_summary.csv の代表セル群（metrics は cell_method の値）。"""
    method: str = "fifo"
    cells: list[SummaryCell] = PField(default_factory=list)


class Exp003Config(_Strict):
    # 背景に使う条件名（setup.yaml conditions の幾何）
    fields: list[str] = PField(min_length=1)
    n_min: int = PField(ge=1)
    n_max: int = PField(ge=1)
    r_min: int = PField(ge=1)
    r_max: int = PField(ge=1)
    u: float = PField(ge=0, default=0.0)
    methods: list[str] = PField(min_length=1)

    # 成果物 ON/OFF（実験別）。出力「仕様」（viz_cells/design_figures/design_summary/summary_cells）は
    # report.yaml＝ReportSpec が単一ソース。休憩 ON/OFF は共有 breaks.enabled（exp003 setup.yaml で true）に一本化。
    output_formats: OutputFormats = PField(default_factory=OutputFormats)


# ---- 統合スキーマ（params/<exp>/setup.yaml）= 世界（ExperimentSpec）＋実験ノブ（Exp00NConfig）----
# 1 実験 = 1 setup.yaml に物理/条件と methods/掃引/出力を同居（per-exp 自己完結）。pydantic 多重継承で
# 両者のフィールドを合流する。setup は PhysicsParams も満たす（sim 注入）。
class Exp001Setup(ExperimentSpec, Exp001Config):
    pass


class Exp002Setup(ExperimentSpec, Exp002Config):
    pass


class Exp003Setup(ExperimentSpec, Exp003Config):
    pass


# exp004: 仕立て比較（9方式 × 全仕立て）。exp001 と同形（method × condition × training の決定論グリッド）。
class RtParams(_Strict):
    """sim_rt の実行パラメータ。dt=tick 幅・max_time=無限ループ安全上限（makespan より十分大に）。"""
    dt: float = PField(default=0.5, gt=0)                 # s  Peng 0001
    max_time: float = PField(default=10_000_000.0, gt=0)  # s 安全弁（done() で早期終了＝コスト0。大規模条件の makespan を十分超える）
    u: float = PField(default=0.0, ge=0)                  # 収穫速度の個人差 CV（0=決定論。予測3変種は u>0 で別物）
    seed: int = PField(default=0, ge=0)                   # 個別 rate 生成の乱数 seed（再現性・基点）
    n_reps: int = PField(default=1, ge=1)                 # 平均する seed 数（u>0 の方式比較用。1=決定論で従来どおり）


def seed_set(seed: int, n_reps: int) -> list[int]:
    """yaml の基点 seed から n_reps 個の seed 母集団 [seed, seed+1, …, seed+n_reps-1] を作る。

    平均する反復（run_rows/run_cells）と図・gif の代表 seed（先頭）の唯一の定義。
    同 rep は全方式で同一 seed＝同じ個人差シナリオで対比する（CRN・公平）。
    """
    return [seed + r for r in range(n_reps)]


class Exp004Config(_Strict):
    methods: list[str] = PField(min_length=1)
    output_formats: OutputFormats = PField(default_factory=OutputFormats)
    rt: RtParams = PField(default_factory=RtParams)    # sim_rt の tick 設定（DES は未使用）
    # 出力「仕様」（viz_cells 等）は report.yaml＝ReportSpec が単一ソース（出力 ON/OFF は output_formats）。


class Exp004Setup(ExperimentSpec, Exp004Config):
    pass


# ---- 速度掃引水準（robot_speed_levels）＝exp005/006/007 の共通部（設計 projects/exp007/04 §B）----
SpeedMps = Annotated[float, PField(gt=0)]           # 速度 [m/s]。要素単位の gt=0 を宣言的に


class SpeedLevelsConfig(_Strict):
    """速度掃引水準 robot_speed_levels を持つ実験の共通部（exp005/006/007 が継承）。

    ドメイン規約（単一ソース）:
      - ロボ速度は robot_speed_levels **だけ**で宣言する（robot: に speed を書いたら load エラー）。
      - 必須・既定なし＝省略・空リストは load エラー（旧 [0.5] ハードコード既定は廃止）。
      - **基準速度は base_speed で明示宣言**（viz/gif・meta・compare の基準ツリー）。省略時は先頭要素
        ＝旧「先頭=基準速度」の位置規約と同値（exp005/006/007 の既存 yaml は無変更で挙動不変）。
        base_speed を書く場合は robot_speed_levels の要素であること（doc07 §1.1・位置規約の廃止）。
      - 全要素が適用される＝各 v で 1 完全ツリー results/<exp>/speed_<v>/… を作る。
    """
    robot_speed_levels: list[SpeedMps] = PField(min_length=1)   # 既定なし＝必須
    base_speed: SpeedMps | None = None                          # 基準速度（省略＝levels 先頭・doc07 §1.2）

    @model_validator(mode="before")
    @classmethod
    def _speed_single_source(cls, data: Any) -> Any:
        """yaml 境界の腐敗防止層: robot.speed の直書きを禁止し、基準速度を physics へ注入する。

        基準速度＝base_speed（宣言時）または robot_speed_levels 先頭（省略時・旧規約と同値）。
        注入により RobotParams.speed（sim が読む物理値・型は float のまま）は常に充足される＝
        下流（sim_rt/theory/PhysicsParams）の型・コードは一切変えない。
        """
        if not isinstance(data, dict):
            return data
        robot = data.get("robot")
        levels = data.get("robot_speed_levels")
        if isinstance(robot, dict) and "speed" in robot:
            raise ValueError(
                "robot.speed は書かない（速度は robot_speed_levels＋base_speed が単一ソース）")
        if not isinstance(levels, list) or not levels:
            raise ValueError(
                "robot_speed_levels は必須（最低 1 値＝その速度で回る。省略・空リストは不可）")
        if isinstance(robot, dict):
            # 基準速度を physics に注入。入力 dict は変異させない（呼び出し側が同じ dict を再利用しても安全）。
            base = data.get("base_speed", levels[0])
            return {**data, "robot": {**robot, "speed": base}}
        return data

    @model_validator(mode="after")
    def _check_speed_levels(self) -> "SpeedLevelsConfig":
        if len(set(self.robot_speed_levels)) != len(self.robot_speed_levels):
            raise ValueError(
                f"robot_speed_levels に重複があります: {self.robot_speed_levels}"
                "（speed_<v>/ のツリー名が衝突する）")
        if self.base_speed is None:                      # 省略＝旧規約（先頭=基準）に正規化
            self.base_speed = self.robot_speed_levels[0]
        elif self.base_speed not in self.robot_speed_levels:
            raise ValueError(
                f"base_speed={self.base_speed} は robot_speed_levels {self.robot_speed_levels} の要素であること"
                "（基準ツリー speed_<base>/ が存在しなくなる）")
        return self


# exp005 Phase 1（H16・ρ 逆転境界）: sim_rt 実行形は exp004 と同一（methods × 仕立て × 条件・rt tick 設定）だが、
# per-exp 自己完結の方針（他 Exp00NConfig と同じく独立＝exp004 の変更が exp005 へ波及しない）に従い専用 Config を持つ。
# Phase 2（2D 横移動・衝突）で collision/motion2d をこの Config に足す＝exp004 を汚さない拡張点（setup.yaml の TBD 参照）。
class Exp005Config(SpeedLevelsConfig):
    methods: list[str] = PField(min_length=1)
    output_formats: OutputFormats = PField(default_factory=OutputFormats)
    rt: RtParams = PField(default_factory=RtParams)    # sim_rt の tick 設定（Phase 2 で dt 再検討）
    # 速度掃引（H14・設計書 exp005/03）は SpeedLevelsConfig.robot_speed_levels（必須・先頭=基準速度）。
    # 旧 robot_speed_sweep は廃止（設計 projects/exp007/04 §A/§B）。


class Exp005Setup(ExperimentSpec, Exp005Config):
    pass


# exp006（u>0 ばらつき・固定休憩[バックログ型]・設計書 projects/exp006/01・02）: sim_rt 実行形は exp005 と同一だが
# per-exp 自己完結の方針で専用 Config を持つ。主軸は u 掃引（作業速度 CV）＝各 u で 1 完全ツリー results/exp006/u_<u>/。
# 固定休憩は共有 breaks（作業者だけ止まりロボは動く＝バックログ型）を setup.yaml で ON/OFF する。
HarvestMode = Literal["zone", "adjacent"]   # 収穫時の作業割当方式の唯一の宣言（zone=均等分割ゾーン / adjacent=最寄り空き単位）


class ULevelsConfig(_Strict):
    """u（作業速度 CV）掃引軸の共通部品（設計 projects/exp008/06。exp006/007/008 で三重複していた宣言＋validator を単一ソース化）。

    各 u で rt.u を上書きし 1 完全ツリー results/<exp>/…/u_<u>/ を作る（掃引軸は config が単一ソース・
    robot_speed_levels と同流儀）。既定=[0.0]（掃引なし＝決定論）。u=0 は run 側で n_reps=1 に落ちる（u_setup）。
    """
    u_levels: list[float] = PField(default=[0.0], min_length=1)

    @model_validator(mode="after")
    def _check_u_levels(self) -> "ULevelsConfig":
        if any(u < 0 for u in self.u_levels):
            raise ValueError(f"u_levels は非負の変動係数 CV のみ: {self.u_levels}")
        return self


class HarvestModesConfig(_Strict):
    """収穫割当モードの掃引軸の共通部品（実験非依存・設計 projects/exp008/06）。

    **宣言は yaml が単一ソース**＝コード側に実験別の既定値を置かない。yaml は次のどちらかを必ず宣言する：
    - `harvest_modes: [adjacent, zone]`（推奨・trainings と同じ流儀＝複数宣言されたら run が全モードを回す。
      ★先頭＝基準モード（viz・表示の主役＝robot_speed_levels の「先頭＝基準速度」と同じ規約））
    - `harvest_mode: zone`（旧来の単数宣言・exp006/007 の既存 yaml＝harvest_modes=[その値] を導出して挙動不変）
    単数 harvest_mode は engine 経路（rep_rows→build_world）が読む「現在値」で、validator が先頭に同期する。
    """
    harvest_modes: list[HarvestMode] | None = None
    harvest_mode: HarvestMode | None = None

    @model_validator(mode="after")
    def _sync_harvest_modes(self) -> "HarvestModesConfig":
        if self.harvest_modes is not None and not self.harvest_modes:
            raise ValueError("harvest_modes は空にできない（最低 1 モード・先頭＝基準）")
        if self.harvest_modes is None and self.harvest_mode is None:
            raise ValueError("harvest_modes（推奨）か harvest_mode を yaml で宣言する（コード既定は置かない・設計 exp008/06）")
        if self.harvest_modes is None:
            self.harvest_modes = [self.harvest_mode]           # 旧 yaml（単数のみ）＝後方互換の導出
            return self
        if len(set(self.harvest_modes)) != len(self.harvest_modes):
            raise ValueError(f"harvest_modes に重複: {self.harvest_modes}")
        if self.harvest_mode is not None and self.harvest_mode != self.harvest_modes[0]:
            raise ValueError(f"harvest_mode={self.harvest_mode} ≠ harvest_modes 先頭={self.harvest_modes[0]}"
                             "（単一ソースは harvest_modes＝単数は書かないか先頭に一致させる）")
        self.harvest_mode = self.harvest_modes[0]              # engine 経路の現在値を先頭に同期
        return self


class Exp006Config(SpeedLevelsConfig, ULevelsConfig, HarvestModesConfig):
    """u 掃引・速度掃引・収穫モードは共通部品（mixin）が単一ソース。exp006 の yaml は harvest_mode: zone を宣言。"""
    methods: list[str] = PField(min_length=1)
    output_formats: OutputFormats = PField(default_factory=OutputFormats)
    rt: RtParams = PField(default_factory=RtParams)    # u/n_reps/seed は rt が単一ソース（u>0 は n_reps 反復で seed 平均）


class Exp006Setup(ExperimentSpec, Exp006Config):
    pass


# exp007（動的・最寄りフリー畝の収穫・設計書 projects/exp007/01）: sim_rt 実行形は exp006 と同一だが per-exp 自己完結の
# 方針で専用 Config を持つ。掃引軸（u・速度・収穫モード）は共通部品（mixin）が単一ソース。
# exp007 の yaml は harvest_mode: adjacent を宣言（主題は adjacent 単独＝zone 基準は exp006 が担う）。
class Exp007Config(SpeedLevelsConfig, ULevelsConfig, HarvestModesConfig):
    methods: list[str] = PField(min_length=1)
    output_formats: OutputFormats = PField(default_factory=OutputFormats)
    rt: RtParams = PField(default_factory=RtParams)      # u=0 決定論で収穫割当の効果を見る（n_reps=1）


class Exp007Setup(ExperimentSpec, Exp007Config):
    pass


# exp008（優先分離・配備可能 gate・設計書 projects/exp008/01・06）: sim_rt 実行形は exp007 と同一だが per-exp 自己完結の
# 方針で専用 Config を持つ（掃引軸 speed×u×harvest_modes は共通 mixin・params は exp007 の完全コピー＋methods 追記）。
# exp008 の yaml は harvest_modes: [adjacent, zone] を宣言＝run が両モードを回す（trainings と同じ流儀・設計書06）。
# Phase 2（設計書02）の degrade: 節は exp007 に触れずこの Config に生やす＝Exp007Config を継承せず並置する理由。
class QueueingValidation(_Strict):
    """P3-1/P3-2 の合否閾値（yaml が単一ソース＝テストにベタ書きしない・§3.4）。"""
    rho_star_tol: float = PField(gt=0, default=0.1)    # ρ* 一致許容（P3-2・図③）
    corr_min: float = PField(ge=0, le=1, default=0.9)  # A_wait–worker_avail の Spearman 下限（P3-1・図①）


class QueueingParams(_Strict):
    """待ち行列・gate モデルの解析対象/係数/閾値（doc03・doc07 §1.1）。値は yaml が単一ソース。

    旧 ratio_sweep（field/N/r_values/v_values/mode の特例ミニ掃引）は doc07 で廃止: R 軸は conditions
    に条件として昇格し（M1〜M8）、速度軸は robot_speed_levels が持つ。ここは**条件名の参照だけ**＝
    解析（--ratio/--econ）は本体ツリー zone/overhead/u=0 から該当条件を選択・集約する（§1.2）。
    """
    conditions: list[str] = PField(default_factory=list)  # R 軸族の条件名（ρ 昇順推奨）。空＝解析しない
    reference_mode: HarvestMode = "zone"                   # 選択集約の基準モード（論文 II-A のモデル対応。∈ harvest_modes は run が検査）
    crossing_predictive: str = "predictive"                # ρ* 交差の 2 曲線＝予測型代表（P3-2。∈ methods は run が検査）
    crossing_gated: str = "wait_aware_reject"              # 同・ゲート側代表
    self_carry_alpha: float | None = PField(default=None, gt=0, le=1)  # 較正 override（省略＝内生 s* を使う・§1.6）
    rho_grid: list[float] = PField(default_factory=list)  # ρ* 探索格子（空＝掃引条件の ρ から生成）
    validation: QueueingValidation = PField(default_factory=QueueingValidation)  # 合否閾値（§6 が読む）


class EconParams(_Strict):
    """台数の経済性評価（projects/exp008/04）。値の単一ソース＝params/exp008/setup.yaml の econ:。

    掃引の幾何・軸は queueing.conditions を共有する（二重定義しない）。econ 未宣言＝経済評価を回さない。
    """
    c_R: float = PField(gt=0)                      # ロボ 1 台あたり時間コスト率 [コスト/(台·h)]（相対）
    c_w: float = PField(gt=0)                      # 作業者 1 人あたり時間コスト率 [コスト/(人·h)]（相対）
    r_max: int = PField(ge=1)                      # R*/argmin の探索上限 [台]
    alpha_max: list[float] = PField(min_length=1)  # 許容自己運搬率の梯子（R_floor・§1.4。scalar は 1 要素に正規化）
    h_day_s: float = PField(gt=0)                  # 1 日の作業可能時間 [s]（D=⌈T_harvest/H_day⌉）
    w_max_s: list[float] = PField(min_length=1)    # 待機許容の梯子 [s]（表①・doc07 §1.4e）
    eff_min: list[float] = PField(default_factory=list)      # Eff 目標の梯子 [-]（空＝Eff 版を出さない）
    cost_ratios: list[float] = PField(default_factory=list)  # c_R/c_w 感度（空＝単点・QA Q7 レンジ）

    @model_validator(mode="before")
    @classmethod
    def _scalar_alpha_to_list(cls, data: Any) -> Any:
        """alpha_max のスカラー宣言（旧形式）を 1 要素の梯子に正規化する（doc07 §1.4e・後方互換）。"""
        if isinstance(data, dict) and isinstance(data.get("alpha_max"), (int, float)):
            return {**data, "alpha_max": [data["alpha_max"]]}
        return data

    @model_validator(mode="after")
    def _check_ladders(self) -> "EconParams":
        if any(w <= 0 for w in self.w_max_s):
            raise ValueError(f"w_max_s は正の秒のみ: {self.w_max_s}")
        if any(not (0.0 < a <= 1.0) for a in self.alpha_max):
            raise ValueError(f"alpha_max は (0,1] のみ: {self.alpha_max}")
        if any(not (0.0 < e < 1.0) for e in self.eff_min):
            raise ValueError(f"eff_min は (0,1) のみ: {self.eff_min}")
        if any(c <= 0 for c in self.cost_ratios):
            raise ValueError(f"cost_ratios は正のみ: {self.cost_ratios}")
        return self


class Exp008Config(SpeedLevelsConfig, ULevelsConfig, HarvestModesConfig):
    methods: list[str] = PField(min_length=1)
    output_formats: OutputFormats = PField(default_factory=OutputFormats)
    rt: RtParams = PField(default_factory=RtParams)
    queueing: QueueingParams | None = None      # 待ち行列解析（doc03・既定 None＝回さない＝既存 run と byte 一致）
    econ: EconParams | None = None              # 台数の経済性評価（doc04・既定 None＝回さない＝既存 run と byte 一致）


class Exp008Setup(ExperimentSpec, Exp008Config):
    pass


class KappaSweepParams(_Strict):
    """積載容量 κ の掃引（cea02）。値は params/cea02_milkrun/setup.yaml の kappa: が単一ソース。"""
    levels: list[int] = PField(min_length=1)     # κ の水準（cea21 で「1 を含める」検査を外した。集計は 1 の行を使わない）
    robots: list[int] = PField(default_factory=list)   # 台数の水準（cea03）。空なら conditions の台数のまま（cea02）

    @model_validator(mode="after")
    def _check(self) -> "KappaSweepParams":
        if any(k < 1 for k in self.levels) or len(set(self.levels)) != len(self.levels):
            raise ValueError(f"kappa.levels は 1 以上・重複なし: {self.levels}")
        if any(r < 1 for r in self.robots) or len(set(self.robots)) != len(self.robots):
            raise ValueError(f"kappa.robots は 1 以上・重複なし: {self.robots}")
        return self


class Cea02Config(SpeedLevelsConfig, ULevelsConfig, HarvestModesConfig):
    methods: list[str] = PField(min_length=1)            # 01 と同じ: History・History-gate
    output_formats: OutputFormats = PField(default_factory=OutputFormats)
    rt: RtParams = PField(default_factory=RtParams)
    kappa: KappaSweepParams


class Cea02Setup(ExperimentSpec, Cea02Config):
    pass


# cea02 の出力仕様（params/cea02_milkrun/report.yaml）
class KappaColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)
    regression: list[str] = PField(default_factory=list)   # 会議版との突き合わせをしない実験は空（cea02 の回し直し）


class KappaPanel(_Strict):
    metric: str                 # cells.csv の列
    ylabel: str


class KappaFigures(_Strict):
    methods: list[str] = PField(min_length=1)
    xlabel: str
    panels: list[KappaPanel] = PField(min_length=1)


class KappaRegressionSpec(_Strict):
    """κ=1 を突き合わせる会議版の結果の所在と指標。"""
    source: str                 # results/<source>/<mode>/speed_<v>/u_<u>/data/summary_rt.csv
    speed: float = PField(gt=0)
    u: float = PField(ge=0)
    metrics: list[str] = PField(min_length=1)
    # 本実験の仕立て名 → 会議版の仕立て名（例 overhead_nocross → overhead）
    aliases: dict[str, str] = PField(default_factory=dict)


class KappaReportSpec(_Strict):
    columns: KappaColumns
    figures: KappaFigures
    regression: KappaRegressionSpec | None = None          # None＝会議版と突き合わせない（cea02 の回し直し）
    # viz（record-once）: 本ランの rep 0 を受動記録し、その bundle からだけ mp4 を描く。主要なセルだけ宣言する。
    viz: VizSpec = PField(default_factory=VizSpec)
    viz_cells: list[VizCellSpec] = PField(default_factory=list)
    viz_kappas: list[int] = PField(default_factory=list)
    viz_modes: list[str] = PField(default_factory=list)


# cea13（作業者の条件・CEA/experiments/projects/13-worker-inputs/plan.md）: 収穫速度と歩く速さを水準ごとに差し替えて、
# cea03・cea07 と同じ掃引（kappa_sweep.run_sweep）を回す。水準と、本体に足す小さな掃引は worker: が単一ソース。
class WorkerLevel(_Strict):
    """作業者の条件の 1 水準。書かない値は picker: の値（基準）のまま。"""
    name: str                                                     # 水準の名前（出力の level 列）
    harvest_rate: float | None = PField(default=None, gt=0)       # 箱/h  収穫速度
    walk_speed_mean: float | None = PField(default=None, gt=0)    # m/s   歩く速さ


class WorkerExtraSweep(_Strict):
    """本体の掃引に足す小さな掃引。水準の一部で、方式と、積載・台数の格子を差し替えて回す。"""
    levels: list[str] = PField(min_length=1)       # 回す水準の名前（worker.levels の name）
    methods: list[str] = PField(min_length=1)      # 方式
    kappa: KappaSweepParams                        # 積載と台数（kappa: と同じ形。積載は 1 を含む。台数は必ず書く）


class WorkerSweepParams(_Strict):
    """作業者の条件の掃引。値は params/cea13_worker_inputs/setup.yaml の worker: が単一ソース。"""
    levels: list[WorkerLevel] = PField(min_length=1)
    extra: list[WorkerExtraSweep] = PField(default_factory=list)


class Cea13Setup(Cea02Setup):
    worker: WorkerSweepParams

    @model_validator(mode="after")
    def _check_worker(self) -> "Cea13Setup":
        """水準の名前が重ならないこと、摘む速さを基準の歩く速さで合わせること、足す掃引が知らない水準を指さないこと、
        台数を必ず書くこと、同じ試行を 2 度回さないこと（1 つの掃引の中でも、掃引の間でも）。"""
        names = [lv.name for lv in self.worker.levels]
        if len(set(names)) != len(names):
            raise ValueError(f"worker.levels の name に重複がある: {names}")
        if self.picker.rate_walk_ref != self.picker.walk_speed_mean:
            raise ValueError(
                f"picker.rate_walk_ref={self.picker.rate_walk_ref} は picker.walk_speed_mean="
                f"{self.picker.walk_speed_mean}（基準の歩く速さ）と同じ値にする")
        blocks = [(names, self.methods, self.kappa)] + [
            (e.levels, e.methods, e.kappa) for e in self.worker.extra]
        seen: set[tuple[str, str, int, int]] = set()
        for levels, methods, grid in blocks:
            unknown = set(levels) - set(names)
            if unknown:
                raise ValueError(
                    f"worker.extra の levels に、worker.levels に無い名前がある: {sorted(unknown)}")
            if not grid.robots:
                raise ValueError("cea13 は台数を kappa.robots（worker.extra では kappa.robots）に書く")
            cells = [(lv, m, r, k) for lv in levels for m in methods
                     for r in grid.robots for k in grid.levels]
            twice = sorted({c for c in cells if c in seen or cells.count(c) > 1})
            if twice:
                raise ValueError(f"同じ試行を 2 度回す設定になっている: {twice[:3]}")
            seen |= set(cells)
        return self


# cea13 の出力仕様（params/cea13_worker_inputs/report.yaml）。列名は記録のフィールド名
# （run_cea13_worker_inputs.py の WorkerRun・WorkerCell）。
class WorkerColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)


class WorkerReportSpec(_Strict):
    columns: WorkerColumns


# cea12（終盤の手伝い・畝間。CEA/experiments/projects/12-help-harvest/plan.md）: 手伝いなし・ありを水準にして、
# 水準ごとに仕立て（畝間の水準）の並びを差し替え、cea03・cea07 と同じ掃引（kappa_sweep.run_sweep）を回す。
class HelpLevel(_Strict):
    """手伝いの 1 水準。"""
    name: str                                      # 水準の名前（出力の help 列）
    enabled: bool                                  # 手伝いありか（picker.help.enabled に入れる）
    trainings: list[str] = PField(min_length=1)    # この水準で回す仕立て（training/<名前>.yaml）


class HelpSweepParams(_Strict):
    """手伝いの掃引。値は params/cea12_help_harvest/setup.yaml の help_sweep: が単一ソース。"""
    levels: list[HelpLevel] = PField(min_length=1)


class Cea12Setup(Cea02Setup):
    help_sweep: HelpSweepParams

    @model_validator(mode="after")
    def _check_help(self) -> "Cea12Setup":
        """水準の名前が重ならないこと、水準の仕立てが trainings にあること、1 つの水準で同じ仕立てを 2 度回さないこと、
        台数を書くこと、手伝いの入り切りは水準だけが決めること（picker.help.enabled は書かない＝偽のまま）。"""
        names = [lv.name for lv in self.help_sweep.levels]
        if len(set(names)) != len(names):
            raise ValueError(f"help_sweep.levels の name に重複がある: {names}")
        for lv in self.help_sweep.levels:
            unknown = set(lv.trainings) - set(self.trainings)
            if unknown:
                raise ValueError(f"help_sweep の水準 {lv.name} に、trainings に無い仕立てがある: {sorted(unknown)}")
            if len(set(lv.trainings)) != len(lv.trainings):
                raise ValueError(f"help_sweep の水準 {lv.name} の trainings に重複がある: {lv.trainings}")
        if not self.kappa.robots:
            raise ValueError("cea12 は台数を kappa.robots に書く")
        if self.picker.help.enabled:
            raise ValueError("cea12 では picker.help.enabled を書かない（手伝いの入り切りは help_sweep.levels が決める）")
        return self


# cea12 の出力仕様（params/cea12_help_harvest/report.yaml）。列名は記録のフィールド名
# （run_cea12_help_harvest.py の HelpRun・HelpCell）。
class HelpColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)


class HelpReportSpec(_Strict):
    columns: HelpColumns


# cea18（手押し運搬車・CEA/experiments/projects/18-handcart/plan.md）: 運搬車の積み方 × 組の人数 × 押す速さの個人差を
# 水準にして、cea03・cea07 と同じ掃引（kappa_sweep.run_sweep）を回す。比べる相手（自分で運ぶ・ロボット）も、同じ人数で回す。
class HandcartLoad(_Strict):
    """運搬車の積み方の 1 水準（箱の大きさと、載せる数）。"""
    name: str                                      # 水準の名前（出力の level 列）
    crate_kg: float = PField(gt=0)                 # kg    箱の容量（crate.capacity に入れる）
    harvest_rate: float = PField(gt=0)             # 箱/h  その箱での収穫速度（picker.harvest_rate に入れる）
    crates: int = PField(ge=1)                     # 箱    1 台に載せる箱の数


class HandcartCompare(_Strict):
    """比べる相手の 1 水準（手押し運搬車を使わない運び方）。"""
    name: str                                      # 水準の名前（出力の level 列）
    method: str                                    # 運び方（methods: の中の 1 つ。handcart 以外）
    crate_kg: float = PField(gt=0)                 # kg    箱の容量
    harvest_rate: float = PField(gt=0)             # 箱/h  その箱での収穫速度
    robots: list[int] = PField(min_length=1)       # 台    回す台数（自分で運ぶだけは 1 台を置くだけ）


class HandcartSweepParams(_Strict):
    """手押し運搬車の掃引。値は params/cea18_handcart/setup.yaml の handcart_sweep: が単一ソース。"""
    loads: list[HandcartLoad] = PField(min_length=1)
    team_sizes: list[int] = PField(min_length=1)           # 人  組の人数
    push_speed_cvs: list[float] = PField(min_length=1)     # -   押して歩く速さの変動係数
    compare: list[HandcartCompare] = PField(default_factory=list)


class Cea18Setup(Cea02Setup):
    handcart_sweep: HandcartSweepParams

    @model_validator(mode="after")
    def _check_handcart(self) -> "Cea18Setup":
        """水準の名前が重ならないこと、運び方が methods にあること、手押し運搬車の入り切りは水準だけが決めること、
        積載は 1 箱だけ・台数は書かないこと、人数が組の人数で割り切れること、どの水準も kg/h の収穫速度が同じこと。"""
        sw = self.handcart_sweep
        names = [x.name for x in sw.loads] + [x.name for x in sw.compare]
        if len(set(names)) != len(names):
            raise ValueError(f"handcart_sweep の name に重複がある: {names}")
        if "handcart" not in self.methods:
            raise ValueError("cea18 は methods に handcart を書く")
        for x in sw.compare:
            if x.method == "handcart" or x.method not in self.methods:
                raise ValueError(f"handcart_sweep.compare の {x.name} の method は、methods の中の handcart 以外: {x.method}")
        if self.picker.handcart.enabled:
            raise ValueError("cea18 では picker.handcart.enabled を書かない（入り切りは handcart_sweep が決める）")
        if list(self.kappa.levels) != [1] or self.kappa.robots:
            raise ValueError("cea18 は kappa.levels を [1] にし、kappa.robots は書かない（台数は handcart_sweep が決める）")
        for size in sw.team_sizes:
            bad = [c.name for c in self.conditions if c.pickers % size]
            if not 1 <= size <= 3 or bad:
                raise ValueError(f"組の人数 {size} は 1〜3 人で、区画の人数を割り切ること: {bad}")
        if len(set(sw.team_sizes)) != len(sw.team_sizes) or len(set(sw.push_speed_cvs)) != len(sw.push_speed_cvs):
            raise ValueError("handcart_sweep の team_sizes・push_speed_cvs に重複がある")
        base = self.crate.capacity * self.picker.harvest_rate
        for x in [*sw.loads, *sw.compare]:
            if abs(x.crate_kg * x.harvest_rate - base) > 1e-9:
                raise ValueError(f"handcart_sweep の {x.name} は、箱の容量 × 収穫速度を {base} kg/h にする")
        return self


# cea18 の出力仕様（params/cea18_handcart/report.yaml）。列名は記録のフィールド名
# （run_cea18_handcart.py の CartRun・CartCell）。
class HandcartColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)


class HandcartReportSpec(_Strict):
    columns: HandcartColumns


# cea16（機体の条件・CEA/experiments/projects/16-vehicle-handling/plan.md）: 箱を扱う時間と走る速さを水準ごとに
# 差し替えて、cea03・cea07 と同じ掃引（kappa_sweep.run_sweep）を回す。水準と、本体に足す小さな掃引は vehicle: が単一ソース。
class VehicleLevel(_Strict):
    """機体の条件の 1 水準。運び方は 1 つ。書かない値は robot:・base_speed の値のまま。

    cea16 では、走る速さの出所は robot_speed_levels（1 つだけ書く）と、この speed の 2 つ。
    """
    name: str                                                          # 水準の名前（出力の level 列）
    method: str                                                        # 運び方（methods: の中の 1 つ）
    exchange_time: float | None = PField(default=None, ge=0)           # s  人との交換（History-gate が読む）
    unload_time_per_crate: float | None = PField(default=None, ge=0)   # s  拠点で 1 箱を降ろす
    ground_load_time: float | None = PField(default=None, ge=0)        # s  畝の箱を 1 箱積む（置き運用が読む）
    speed: float | None = PField(default=None, gt=0)                   # m/s  走る速さ


class VehicleExtraSweep(_Strict):
    """本体の掃引に足す小さな掃引。水準の一部で、積載・台数の格子を差し替えて回す（運び方は水準のもの）。"""
    levels: list[str] = PField(min_length=1)       # 回す水準の名前（vehicle.levels の name）
    kappa: KappaSweepParams                        # 積載と台数（kappa: と同じ形。積載は 1 を含む。台数は必ず書く）


class VehicleSweepParams(_Strict):
    """機体の条件の掃引。値は params/cea16_vehicle_handling/setup.yaml の vehicle: が単一ソース。"""
    levels: list[VehicleLevel] = PField(min_length=1)
    extra: list[VehicleExtraSweep] = PField(default_factory=list)


class Cea16Setup(Cea02Setup):
    vehicle: VehicleSweepParams

    @model_validator(mode="after")
    def _check_vehicle(self) -> "Cea16Setup":
        """水準の名前が重ならないこと、水準の運び方が methods: にあること、足す掃引が知らない水準を指さないこと、
        台数を必ず書くこと、同じ試行を 2 度回さないこと（1 つの掃引の中でも、掃引の間でも）。

        重なりは（水準の名前, 台数, 積載）で見る。名前が違って値が同じ水準は、ここでは見ない（テストが見る）。
        """
        names = [lv.name for lv in self.vehicle.levels]
        if len(set(names)) != len(names):
            raise ValueError(f"vehicle.levels の name に重複がある: {names}")
        strange = sorted({lv.method for lv in self.vehicle.levels} - set(self.methods))
        if strange:
            raise ValueError(f"vehicle.levels の method に、methods: に無い運び方がある: {strange}")
        blocks = [(names, self.kappa)] + [(e.levels, e.kappa) for e in self.vehicle.extra]
        seen: set[tuple[str, int, int]] = set()
        for levels, grid in blocks:
            unknown = set(levels) - set(names)
            if unknown:
                raise ValueError(
                    f"vehicle.extra の levels に、vehicle.levels に無い名前がある: {sorted(unknown)}")
            if not grid.robots:
                raise ValueError("cea16 は台数を kappa.robots（vehicle.extra では kappa.robots）に書く")
            cells = [(lv, r, k) for lv in levels for r in grid.robots for k in grid.levels]
            twice = sorted({c for c in cells if c in seen or cells.count(c) > 1})
            if twice:
                raise ValueError(f"同じ試行を 2 度回す設定になっている: {twice[:3]}")
            seen |= set(cells)
        return self


# cea16 の出力仕様（params/cea16_vehicle_handling/report.yaml）。列名は記録のフィールド名
# （run_cea16_vehicle_handling.py の VehicleRun・VehicleCell）。
class VehicleColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)


class VehicleReportSpec(_Strict):
    columns: VehicleColumns


# cea20（棚の下の高さと段積み・CEA/experiments/projects/20-stack-height/plan.md）: 積載を、機体・箱・房の下の空き・
# 人が積む高さ・現場で積む段の上限から決めて（domain.stacking）、箱の種類ごとに cea03 と同じ掃引を回す。シミュレーターは変えない。
class StackCrate(_Strict):
    """箱の種類（cea20）。"""
    capacity: float = PField(gt=0)                 # kg  1 箱に入れる量（箱の種類ごとに crate.capacity を差し替える）
    tare: float = PField(ge=0)                     # kg  箱だけの重さ
    height: float = PField(gt=0)                   # m   積み重ねた時の 1 段の高さ


class StackBody(_Strict):
    """機体（cea20）。実在する運搬の機体の資料の値を書く。"""
    deck_height: float = PField(gt=0)              # m   荷台の面の地上高
    height: float = PField(gt=0)                   # m   全高（ハンドルなど、いちばん高い所）
    payload: float = PField(gt=0)                  # kg  最大積載
    flat: dict[str, int] = PField(min_length=1)    # 箱の種類の名前（stacking.crates）→ 平積み 1 段の箱の数


class StackingParams(_Strict):
    """段積みの掃引。値は params/cea20_stack_height/setup.yaml の stacking: が単一ソース。"""
    fruit_clearance: float = PField(gt=0)          # m   まだ摘んでいない房の下端の地上高（機体と荷は、これより低く）
    lift_height: float = PField(gt=0)              # m   人が箱を積む高さの上限（荷の上端は、これ以下）
    max_levels: int = PField(ge=1)                 # 段  現場で積む段の上限（「上限まで」は、これより多く積まない）
    crates: dict[str, StackCrate] = PField(min_length=1)
    bodies: dict[str, StackBody] = PField(min_length=1)
    stacks: list[Literal["flat", "max"]] = PField(min_length=1)   # 積み方: 平積み（1 段）・上限まで


class Cea20Setup(Cea02Setup):
    stacking: StackingParams

    @model_validator(mode="after")
    def _check_stacking(self) -> "Cea20Setup":
        """積載を kappa.levels に直に書かないこと（[1] だけ）、台数を必ず書くこと、積み方が重ならないこと、機体が
        知らない箱の種類を指さないこと、どの箱の種類にも機体が 1 つはあること、平積みの数が 1 以上であること、
        機体の全高が荷台の面より低くないこと、
        全部の組（機体 × 箱 × 積み方）が、高さと重さの検査（stacking.load）を通ること。"""
        st = self.stacking
        if self.kappa.levels != [1]:
            raise ValueError("cea20 は積載を stacking: から決める。kappa.levels は [1] と書く")
        if not self.kappa.robots:
            raise ValueError("cea20 は台数を kappa.robots に書く")
        if len(set(st.stacks)) != len(st.stacks):
            raise ValueError(f"stacking.stacks に重複がある: {st.stacks}")
        for name, body in st.bodies.items():
            strange = [c for c in body.flat if c not in st.crates]
            if strange:
                raise ValueError(
                    f"stacking.bodies.{name}.flat に、stacking.crates に無い箱の種類がある: {strange}")
            if body.height < body.deck_height:
                raise ValueError(f"stacking.bodies.{name}: 全高 {body.height} m が荷台の面 "
                                 f"{body.deck_height} m より低い")
            if any(n < 1 for n in body.flat.values()):
                raise ValueError(f"stacking.bodies.{name}.flat の箱の数は 1 以上: {body.flat}")
        for cname, crate in st.crates.items():
            users = [name for name, body in st.bodies.items() if cname in body.flat]
            if not users:
                raise ValueError(f"箱の種類 {cname} を積む機体が、stacking.bodies に 1 つも無い")
            box = stacking.Crate(crate.capacity, crate.tare, crate.height)
            for name in users:
                b = st.bodies[name]
                body = stacking.Body(b.deck_height, b.height, b.payload, b.flat[cname])
                for stack in st.stacks:
                    try:
                        stacking.load(body, box, st.fruit_clearance, st.lift_height,
                                      st.max_levels, stack)
                    except ValueError as e:
                        raise ValueError(f"機体 {name}・箱 {cname}・積み方 {stack}: {e}") from e
        return self


# cea20 の出力仕様（params/cea20_stack_height/report.yaml）。列名は記録のフィールド名
# （run_cea20_stack_height.py の StackRun・StackCell・LoadRow）。
class StackColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)
    loads: list[str] = PField(min_length=1)


class StackReportSpec(_Strict):
    columns: StackColumns


# cea15 F18（15-10: 2 箱まとめて運ぶ・CEA/experiments/projects/15-sim-fixes/F18-two-crate-carry.md）。
class TwoCrateCase(_Strict):
    """掃引 1 つ。箱の種類・自分で運ぶ時に 1 回に持つ箱の数・運び方・仕立て・台数・積載。"""
    name: str
    method: Literal["self_transport", "predictive_adaptive_reject"]
    crate: str                                         # two_crates.crates の名前
    carry: int = PField(ge=1, le=2)                    # 箱  picker.self_carry_crates に入れる値
    trainings: list[str] = PField(min_length=1)
    robots: list[int] = PField(min_length=1)           # 台  kappa.robots に入れる値
    kappa: list[int] = PField(min_length=1)            # 箱  kappa.levels に入れる値


class TwoCratesParams(_Strict):
    """2 箱運びの掃引。値は params/cea15_two_crates/setup.yaml の two_crates: が単一ソース。"""
    crates: dict[str, float]                           # 箱の種類 → 1 箱に入れる量 [kg]
    cases: list[TwoCrateCase] = PField(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "TwoCratesParams":
        names = [c.name for c in self.cases]
        if len(set(names)) != len(names):
            raise ValueError(f"two_crates.cases の name が重なっている: {names}")
        strange = [c.crate for c in self.cases if c.crate not in self.crates]
        if strange:
            raise ValueError(f"two_crates.cases に、two_crates.crates に無い箱の種類がある: {strange}")
        if any(kg <= 0 for kg in self.crates.values()):
            raise ValueError(f"two_crates.crates の 1 箱の量は 0 より大きく: {self.crates}")
        return self


class Cea15TwoCratesSetup(Cea02Setup):
    two_crates: TwoCratesParams


# cea15 F18 の出力仕様（params/cea15_two_crates/report.yaml）。列名は記録のフィールド名
# （run_cea15_two_crates.py の CarryRun・CarryCell）。
class CarryColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)


class CarryReportSpec(_Strict):
    columns: CarryColumns


# cea16-2（遠隔操作・1 人 2 台・CEA/experiments/projects/16-2-remote-two-vehicles/plan.md）。
class RemoteCase(_Strict):
    """掃引 1 つ。1 人が受け持つ台の数・切り替えの秒・台数・積載。"""
    name: str
    per_operator: int = PField(ge=1, le=2)             # 台  robot.per_operator に入れる値
    switch_time: float = PField(ge=0)                  # s   robot.switch_time に入れる値
    robots: list[int] = PField(min_length=1)           # 台  kappa.robots に入れる値
    kappa: list[int] = PField(min_length=1)            # 箱  kappa.levels に入れる値

    @model_validator(mode="after")
    def _check(self) -> "RemoteCase":
        odd = [r for r in self.robots if r % self.per_operator]
        if odd:
            raise ValueError(f"remote.cases {self.name}: 1 人 {self.per_operator} 台の台数は {self.per_operator} の倍数だけ: {odd}")
        return self


class DtCell(_Strict):
    """刻みの一致の 1 組（区画・仕立て・台数）。"""
    cond: str
    training: str
    robots: int = PField(ge=2)

    @model_validator(mode="after")
    def _check(self) -> "DtCell":
        if self.robots % 2:
            raise ValueError(f"remote.dt_check.cells: 1 人 2 台でも回すので、台数は偶数だけ: {self.robots}")
        return self


class DtCheck(_Strict):
    """刻みの一致（組 × 1 人 1 台・1 人 2 台 × 刻み 2）。"""
    dt_fine: float = PField(gt=0)                      # s   細かい刻み
    kappa: int = PField(ge=1)                          # 箱
    switch_time: float = PField(ge=0)                  # s   1 人 2 台の切り替えの秒
    tolerance: float = PField(gt=0)                    # -   完了時間の差の基準（|差| ÷ 細かい刻みの完了時間）
    cells: list[DtCell] = PField(min_length=1)


class RemoteParams(_Strict):
    """遠隔操作の掃引。値は params/cea16_remote_two/setup.yaml の remote: が単一ソース。"""
    cases: list[RemoteCase] = PField(min_length=1)
    dt_check: DtCheck

    @model_validator(mode="after")
    def _check(self) -> "RemoteParams":
        names = [c.name for c in self.cases]
        if len(set(names)) != len(names):
            raise ValueError(f"remote.cases の name が重なっている: {names}")
        cells = [(c.cond, c.training, c.robots) for c in self.dt_check.cells]
        if len(set(cells)) != len(cells):
            raise ValueError(f"remote.dt_check.cells が重なっている: {cells}")
        return self


class Cea16RemoteSetup(Cea02Setup):
    remote: RemoteParams

    @model_validator(mode="after")
    def _check_remote(self) -> "Cea16RemoteSetup":
        conds = {c.name for c in self.conditions}
        strange = [(c.cond, c.training) for c in self.remote.dt_check.cells
                   if c.cond not in conds or c.training not in self.trainings]
        if strange:
            raise ValueError(f"remote.dt_check.cells に、conditions・trainings に無い区画・仕立てがある: {strange}")
        return self


# cea16-2 の出力仕様（params/cea16_remote_two/report.yaml）。列名は記録のフィールド名
# （run_cea16_remote_two.py の RemoteRun・RemoteCell・DtRow）。
class RemoteColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)
    dt: list[str] = PField(min_length=1)


class RemoteReportSpec(_Strict):
    columns: RemoteColumns


# cea01（作業者数の最適化・CEA/experiments/projects/01-crew-size/plan.md）: 台数 R を固定して作業者数 N を掃引する。
# sim_rt の実行形は exp008 と同じ（速度 × u × 割当の掃引軸は共通 mixin）。N × R の格子は crew: が単一ソース。
class CrewSweepParams(_Strict):
    """作業者数の掃引と費用比。値は params/cea01_crew_size/setup_<部分>.yaml の crew: が単一ソース。"""
    field: str                                         # 基準の圃場（conditions の name。幅と長さを使う）
    robots: list[int] = PField(min_length=1)           # 台数の水準 [台]
    pickers: list[int] = PField(min_length=1)          # 作業者数の水準 [人]
    reference_method: str                              # ロボットなしの基準の方式（methods には入れない）
    gated_methods: list[str] = PField(default_factory=list)   # 自己運搬ゲートつきの方式（予測の頭打ちに使う）
    cost_ratios: list[float] = PField(min_length=1)    # 費用比 c_R/c_w [-]

    @model_validator(mode="after")
    def _check_levels(self) -> "CrewSweepParams":
        if any(r < 1 for r in self.robots) or any(n < 1 for n in self.pickers):
            raise ValueError(f"robots / pickers は 1 以上のみ: {self.robots} / {self.pickers}")
        if len(set(self.robots)) != len(self.robots) or len(set(self.pickers)) != len(self.pickers):
            raise ValueError(f"robots / pickers に重複がある: {self.robots} / {self.pickers}")
        if any(x <= 0 for x in self.cost_ratios):
            raise ValueError(f"cost_ratios は正のみ: {self.cost_ratios}")
        return self


class Cea01Config(SpeedLevelsConfig, ULevelsConfig, HarvestModesConfig):
    methods: list[str] = PField(min_length=1)
    output_formats: OutputFormats = PField(default_factory=OutputFormats)
    rt: RtParams = PField(default_factory=RtParams)
    crew: CrewSweepParams


class Cea01Setup(ExperimentSpec, Cea01Config):
    @model_validator(mode="after")
    def _check_crew(self) -> "Cea01Setup":
        """crew.field が conditions に在ること、基準の方式が methods に無いこと、gated が methods の部分集合であること。"""
        names = [c.name for c in self.conditions]
        if self.crew.field not in names:
            raise ValueError(f"crew.field={self.crew.field!r} は conditions {names} に無い")
        if self.crew.reference_method in self.methods:
            raise ValueError(f"基準の方式 {self.crew.reference_method!r} は methods に入れない（基準は別に回す）")
        unknown = set(self.crew.gated_methods) - set(self.methods)
        if unknown:
            raise ValueError(f"crew.gated_methods に methods に無い方式がある: {sorted(unknown)}")
        return self


# cea01 の出力仕様（params/cea01_crew_size/report.yaml）。何を出すかはここで宣言し、Python は計算方法だけを持つ。
class CrewColumns(_Strict):
    """CSV ごとの出力列。列名は記録のフィールド名（crew_results.check_columns が実在を検査）。"""
    runs: list[str] = PField(min_length=1)
    cost: list[str] = PField(min_length=1)
    nstar: list[str] = PField(min_length=1)


class CrewPanel(_Strict):
    metric: str                 # cost.csv の列
    ylabel: str                 # 単位つきの軸ラベル
    with_reference: bool = True   # ロボットなしの基準を破線で重ねるか


class CrewFigures(_Strict):
    methods: list[str] = PField(min_length=1)   # 図を描く方式
    reference_label: str
    xlabel: str
    panels: list[CrewPanel] = PField(min_length=1)


class CrewStdout(_Strict):
    u: float = PField(ge=0)     # 標準出力に出す u（速度は setup の base_speed）


class CrewVizCell(_Strict):
    """01 の mp4 を描く 1 セル（人数 × 台数の格子の 1 点）。本ランと同じ seed で記録付きに回し直し、指標が
    runs.csv の行と厳密一致することを確かめてから描く。"""
    training: str
    mode: str
    method: str
    N: int = PField(ge=1)
    R: int = PField(ge=1)
    u: float = PField(default=0.0, ge=0)
    window: tuple[float, float]                 # 描く時間窓 [t0, t1] [s]


class CrewReportSpec(_Strict):
    columns: CrewColumns
    figures: CrewFigures
    stdout: CrewStdout
    viz: VizSpec = PField(default_factory=VizSpec)
    viz_cells: list[CrewVizCell] = PField(default_factory=list)


# cea15_traffic（すれ違いと混雑・CEA/experiments/projects/15-sim-fixes/F9-passing-congestion.md §2.9）:
# 機体 × 箱の種類の組を、かたまり（passing.blocks）で書く。回すスクリプトが、かたまりごとに traffic: を組む。
NO_BODY = "none"                                   # かたまりの body がこの名前なら、混雑なし（traffic を持たせない）


class PassingCrate(CrateSize):
    """箱の種類: 外寸と、1 箱に入れる量。"""
    capacity: float = PField(gt=0)                 # kg


class PassingBody(VehicleBody):
    """機体: 外形と、箱の種類ごとの積める数。"""
    kappa: dict[str, int] = PField(min_length=1)   # 箱の種類の名前（passing.crates）→ 積める数 [箱]

    @model_validator(mode="after")
    def _counts_positive(self) -> "PassingBody":
        if any(n < 1 for n in self.kappa.values()):
            raise ValueError(f"機体の積める数は 1 以上: {self.kappa}")
        return self


class TrafficBlock(_Strict):
    """回すかたまり: 機体 1 つ × 箱の種類 1 つ × 仕立て × 運び方（× 積載。混雑なしの時だけ書く）。"""
    body: str                                      # 機体の名前（passing.bodies）。none は混雑なし
    crate: str                                     # 箱の種類の名前（passing.crates）
    trainings: list[str] = PField(min_length=1)
    methods: list[str] = PField(min_length=1)
    kappa: list[int] = PField(default_factory=list)   # 積載 [箱]。機体のかたまりは書かない（機体の表で決まる）


class PassingSweep(_Strict):
    """混雑の掃引。値は params/cea15_traffic/setup.yaml の passing: が単一ソース。"""
    crates: dict[str, PassingCrate] = PField(min_length=1)
    bodies: dict[str, PassingBody] = PField(min_length=1)
    common: TrafficCommon
    blocks: list[TrafficBlock] = PField(min_length=1)

    def loads(self, block: TrafficBlock) -> list[int]:
        """かたまりで回す積載: 混雑なしは書いた並び、機体のかたまりは、機体の表の、その箱の積める数 1 つ。"""
        if block.body == NO_BODY:
            return list(block.kappa)
        return [self.bodies[block.body].kappa[block.crate]]


class Cea15TrafficSetup(Cea02Setup):
    passing: PassingSweep

    @model_validator(mode="after")
    def _check_passing(self) -> "Cea15TrafficSetup":
        """読む時に止める物（計画書 (e1)・(w1)）。番号は、計画書 §6.2 の「止める設定」の表の 1〜14。"""
        ps = self.passing
        if self.traffic is not None:                                              # 1
            raise ValueError("cea15_traffic は traffic: を直に書かない（passing: から組む）")
        if NO_BODY in ps.bodies:                                                  # 2
            raise ValueError(f"passing.bodies に、機体の名前 {NO_BODY} は使えない（混雑なしの印）")
        if not self.kappa.robots:                                                 # 3
            raise ValueError("cea15_traffic は台数を kappa.robots に書く")
        for name, body in ps.bodies.items():                                      # 4
            strange = sorted(c for c in body.kappa if c not in ps.crates)
            if strange:
                raise ValueError(
                    f"passing.bodies.{name}.kappa に、passing.crates に無い箱の種類がある: {strange}")
        for name, body in ps.bodies.items():                                      # 12 (w1)
            if body.turn != "in_place":
                raise ValueError(f"passing.bodies.{name}: 回り方 {body.turn} の機体は扱わない"
                                 "（枕地で曲がれるかを決めるのは、その場で回る機体だけ。(w1)）")
        names = [c.name for c in self.conditions]                                 # 13 (e1)
        if len(set(names)) != len(names):
            raise ValueError(f"区画の名前に重複がある（同じ試行を 2 度回す）: {names}")
        if len(set(self.u_levels)) != len(self.u_levels):                         # 14 (e1)
            raise ValueError(f"u_levels に重複がある（同じ試行を 2 度回す）: {self.u_levels}")
        seen: set[tuple[str, str, str, str, int]] = set()
        for i, b in enumerate(ps.blocks):
            at = f"passing.blocks[{i}]"
            if b.crate not in ps.crates:                                          # 5
                raise ValueError(f"{at}: 箱の種類 {b.crate} が passing.crates に無い")
            if b.body == NO_BODY:
                if not b.kappa:                                                   # 6
                    raise ValueError(f"{at}: 混雑なし（body: {NO_BODY}）は、回す積載を kappa に書く")
            else:
                if b.body not in ps.bodies:                                       # 7
                    raise ValueError(f"{at}: 機体 {b.body} が passing.bodies に無い")
                if b.kappa:                                                       # 8
                    raise ValueError(f"{at}: 機体のかたまりは kappa を書かない（機体の表の積める数で決まる）")
                if b.crate not in ps.bodies[b.body].kappa:                        # 9
                    raise ValueError(f"{at}: 機体 {b.body} の表に、箱 {b.crate} の積める数が無い")
            loads = ps.loads(b)
            for label, got, known in (("trainings", b.trainings, self.trainings),  # 10
                                      ("methods", b.methods, self.methods),
                                      ("積載", loads, self.kappa.levels)):
                strange_v = [v for v in got if v not in known]
                if strange_v:
                    raise ValueError(f"{at}: {label} に、設定に無い値がある: {strange_v}")
            for t in b.trainings:                                                 # 11
                for m in b.methods:
                    for k in loads:
                        key = (b.body, b.crate, t, m, k)
                        if key in seen:
                            raise ValueError(f"{at}: 同じ試行を 2 度回す書き方: {key}")
                        seen.add(key)
        return self


# cea15_traffic の出力仕様（params/cea15_traffic/report.yaml）。列名は記録のフィールド名
# （run_cea15_traffic.py の TrafficRun・TrafficCell）。
class TrafficColumns(_Strict):
    runs: list[str] = PField(min_length=1)
    cells: list[str] = PField(min_length=1)


class TrafficReportSpec(_Strict):
    columns: TrafficColumns


# cea14_cart_transport（乗り物で運ぶ・CEA/experiments/projects/14-cart-transport/plan.md §6.5）:
# 部分（A・B・C）の基準と、基準から変える値だけを書いた水準の行（cart.levels）で組む。回すスクリプトが、行ごとに
# traffic:・haul:・積載・時間を組む。自分で運ぶだけの行（part: self）は、混雑も 14 も書かない世界。
SELF_PART = "self"


class CartBody(VehicleBody):
    """乗り物: 外形・回り方・荷台の高さ・箱の種類ごとの積める数と段の数（§3.2）。"""
    bed_height: float | None = PField(default=None, gt=0)   # m  荷台の床の高さ（棚を通る機体だけ要る）
    kappa: dict[str, int] = PField(min_length=1)            # 箱の種類 → 積める数 [箱]
    tiers: dict[str, int] = PField(min_length=1)            # 箱の種類 → 積む段の数


class CartValues(_Strict):
    """1 水準の値。基準（cart.base の部分）に、水準の行の set を重ねて、全部がそろう。"""
    body: str | None = None
    speed: float | None = PField(default=None, gt=0)        # m/s  走る速さ
    load: float | None = PField(default=None, ge=0)         # s  1 箱を載せる・積む（C は容器を空ける）。ground_load_time
    unload: float | None = PField(default=None, ge=0)       # s  拠点で 1 箱を降ろす。unload_time_per_crate
    transfer: float | None = PField(default=None, ge=0)     # s  C: 拠点での積み替え（1 回にまとめて）。unload_time
    cross: float | None = PField(default=None, ge=0)        # s  垣根 1 枚越しに渡す
    reposition_m: float | None = PField(default=None, gt=0)


class CartLevel(_Strict):
    """水準の行: 部分・作る用か検証用か・仕立て・箱の種類と、基準から変える値。"""
    name: str
    part: Literal["A", "B", "C", "self"]
    split: Literal["build", "check"]
    trainings: list[str] = PField(min_length=1)
    crates: list[str] = PField(min_length=1)
    set: CartValues = PField(default_factory=CartValues)


class CartSweep(_Strict):
    crates: dict[str, PassingCrate] = PField(min_length=1)
    bodies: dict[str, CartBody] = PField(min_length=1)
    common: TrafficCommon
    clearance: float = PField(gt=0)                         # m  棚の下の房の下の空き（20 と同じ値）
    base: dict[str, CartValues]                             # 部分 → 基準の値
    levels: list[CartLevel] = PField(min_length=1)

    def values(self, level: CartLevel) -> CartValues:
        """水準の値: 部分の基準に、行の set を重ねた物。"""
        base = self.base[level.part].model_dump()
        base.update({k: v for k, v in level.set.model_dump().items() if v is not None})
        return CartValues(**base)


class Cea14CartSetup(Cea02Setup):
    cart: CartSweep

    @model_validator(mode="after")
    def _check_cart(self) -> "Cea14CartSetup":
        """読む時に止める物（計画書 §2.12・§6.5）。"""
        c = self.cart
        if self.traffic is not None or self.haul is not None:
            raise ValueError("cea14_cart_transport は traffic:・haul: を直に書かない（cart: から組む）")
        if set(c.base) != {"A", "B", "C", SELF_PART}:
            raise ValueError(f"cart.base は A・B・C・self の 4 つを書く: {sorted(c.base)}")
        names = [lv.name for lv in c.levels]
        if len(set(names)) != len(names):
            raise ValueError(f"cart.levels の名前に重複がある: {names}")
        seen: set[tuple[object, ...]] = set()
        for lv in c.levels:
            at = f"cart.levels.{lv.name}"
            v = c.values(lv)
            for t in lv.trainings:
                if t not in self.trainings:
                    raise ValueError(f"{at}: 仕立て {t} が trainings に無い")
            for k in lv.crates:
                if k not in c.crates:
                    raise ValueError(f"{at}: 箱の種類 {k} が cart.crates に無い")
            if lv.part == SELF_PART:
                continue
            need = ["body", "speed", "load", "reposition_m"] + (["transfer"] if lv.part == "C" else ["unload"])
            need += [] if lv.part == "A" else ["cross"]
            lack = [f for f in need if getattr(v, f) is None]
            if lack:
                raise ValueError(f"{at}: 基準にも行にも無い値: {lack}")
            if v.body not in c.bodies:
                raise ValueError(f"{at}: 機体 {v.body} が cart.bodies に無い")
            b = c.bodies[v.body]
            for k in lv.crates:
                if k not in b.kappa or k not in b.tiers:
                    raise ValueError(f"{at}: 機体 {v.body} の表に、箱 {k} の積める数・段の数が無い")
                if "overhead" in lv.trainings:
                    if b.bed_height is None:
                        raise ValueError(f"{at}: 棚を通る機体 {v.body} は bed_height を書く")
                    h = b.bed_height + c.crates[k].height * b.tiers[k]
                    if h > c.clearance + 1e-9:
                        raise ValueError(f"{at}: 箱を積んだ高さ {h:.3f} m が、棚の下の空き {c.clearance} m を超える（§2.10）")
            for t in lv.trainings:
                for k in lv.crates:
                    key = (lv.part, t, k, tuple(sorted(v.model_dump().items())))
                    if key in seen:
                        raise ValueError(f"{at}: 同じ試行を 2 度回す書き方: {key[:3]}")
                    seen.add(key)
        return self


SETUP_SCHEMAS = {
    "cea15_traffic": Cea15TrafficSetup,     # 15-4: 03・07 の型に、混雑の掃引（passing:）を足す
    "exp001": Exp001Setup,
    "exp002": Exp002Setup,
    "exp003": Exp003Setup,
    "exp004": Exp004Setup,
    "exp005": Exp005Setup,
    "exp006": Exp006Setup,
    "exp007": Exp007Setup,
    "exp008": Exp008Setup,
    "cea02_milkrun": Cea02Setup,            # 追加
    "cea03_milkrun_sweep": Cea02Setup,      # cea03: 02 と同じ型（kappa.robots で台数を振る）
    "cea03b_cross_aisles": Cea02Setup,      # cea03b: 03 と同じ型（conditions の aisle_spacing で通路を置く）
    "cea07_crate_buffer": Cea02Setup,       # cea07: 03 と同じ型（方式が置き運用 ground_oldest）
    "cea08_field_inputs": Cea02Setup,       # cea08: 03・07 と同じ型（仕立ての設定を反収の水準ごとに持つ）
    "cea09_zone": Cea02Setup,               # cea09: 03 と同じ型（区域固定を 2・3 台で回す）
    "cea09_pair": Cea02Setup,               # cea09: 03 と同じ型（台数 = 人数で、共有・区域固定・追従 F1・F2 を回す）
    "cea10_depot_relocation": Cea02Setup,   # cea10: 03・07 と同じ型（区画が拠点の置き方を持つ）
    "cea11_cross_aisle": Cea02Setup,        # cea11: 10 と同じ型（区画が、横断用の通路と、拠点を置く線を持つ）
    "cea12_help_harvest": Cea12Setup,       # cea12: 03・07 の型に、手伝いの水準（help_sweep:）を足す
    "cea13_worker_inputs": Cea13Setup,      # cea13: 03・07 の型に、作業者の水準（worker:）を足す
    "cea16_vehicle_handling": Cea16Setup,   # cea16: 03・07 の型に、機体の水準（vehicle:）を足す
    "cea19_crop_unevenness": Cea02Setup,    # cea19: 03・07 と同じ型（区画が、その年の実の付き方を持つ）
    "cea20_stack_height": Cea20Setup,       # cea20: 03 の型に、段積みの決まり（stacking:）を足す
    "cea15_two_crates": Cea15TwoCratesSetup,   # cea15 F18: 03 の型に、2 箱運びの掃引（two_crates:）を足す
    "cea18_handcart": Cea18Setup,           # cea18: 03・07 の型に、手押し運搬車の水準（handcart_sweep:）を足す
    "cea16_remote_two": Cea16RemoteSetup,   # cea16-2: 03 の型に、遠隔操作の掃引（remote:）を足す
    "cea21_impassable": Cea02Setup,         # cea21: 19 と同じ型（区画が、通れない所を持つ）
    "cea21_slope": Cea13Setup,              # cea21: 13 と同じ型（積載と、作業者の歩く速さを振る）
    "cea21_shut": Cea02Setup,               # cea21: cea21_impassable と同じ型（区画が、手で置いた入れない区間を持つ）
    "cea14_cart_transport": Cea14CartSetup,  # cea14: 03 の型に、乗り物で運ぶ水準（cart:）を足す


    "cea01_crew_size": Cea01Setup,          # 追加
}
