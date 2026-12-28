"""入力の項目・範囲と、YAML の読み書き。画面の欄も、ここの表から作る。"""
from __future__ import annotations

from dataclasses import dataclass

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from pydantic import Field as PField

from . import ROOT  # noqa: F401  （import の道を通す）
import pick6 as P
import run_final_a as A

WAYS = {                       # 画面の運搬手段 → (芯の運び方, pick6 の種類, 名前)
    "self1": ("self1", "self", "自分で運ぶ（1 箱ずつ）"),
    "self2": ("self2", "self", "自分で運ぶ（10 kg を 2 箱ずつ）"),
    "handcart": ("handcart", "handcart", "手押しの運搬車"),
    "cart_wait": ("cart_wait", "cart", "運転する運搬車（置き場で待つ）"),
    "cart_near": ("cart_near", "cart", "運転する運搬車（近くに止まる）"),
    "remote": ("hand", "remote", "遠隔操作の運搬車（人が積む）"),
    "follow_f1": ("follow_f1", "follow", "追従ロボット（人が載せる）"),
    "follow_f2": ("follow_f2", "follow", "追従ロボット（満載で畝に置き、機構が扱う）"),
    "hand": ("hand", "hand", "自律走行ロボット（人が積む）"),
    "mech": ("mech", "mech", "自律走行ロボット（機構が積む）"),
}
ROBOT_KINDS = ("remote", "follow", "hand", "mech")       # 許容利用料金を出す種類
BODIES = {"": "混雑を入れない", "w038": "混雑あり・幅 0.38 m", "w060": "混雑あり・幅 0.60 m", "w132": "混雑あり・幅 1.32 m",
          "big": "混雑あり・幅 0.58 m × 長さ 1.40 m（約 100 kg 積み）"}
SPACING_FIT = {"vsp": (2.0, 3.5), "overhead": (2.5, 6.0), "overhead_nocross": (2.5, 6.0)}
WALK0 = 0.79                                             # もとの設定の歩く速さ [m/s]


@dataclass(frozen=True)
class Item:
    group: str
    key: str
    label: str
    default: object
    unit: str = ""
    lo: float = 0.0                          # 受け付ける範囲
    hi: float = 0.0
    fit: tuple[float, float] | None = None   # 式の係数を合わせた計算で使った範囲
    step: float = 0.0
    choices: dict[str, str] | None = None
    help: str = ""


ITEMS = (
    Item("field", "W", "区画の幅", 100.0, "m", 5, 1000, (40, 200), 5),
    Item("field", "H", "畝の長さ", 50.0, "m", 5, 500, (25, 150), 5),
    Item("field", "training", "仕立て", "overhead",
         choices={"overhead": "棚（下を横切れる）", "overhead_nocross": "棚（横切れない）", "vsp": "垣根"}),
    Item("field", "spacing", "畝間", 4.0, "m", 1, 12, None, 0.1),
    Item("field", "yield_x", "収量（基準の反収の倍率）", 1.0, "倍", 0.1, 5, (0.6, 1.6), 0.1,
         help="基準は、棚 1.6 kg/m²、垣根 1.3 kg/m²"),
    Item("work", "rate", "収穫速度（20 kg の箱に換算）", 3.5, "箱/h", 0.2, 30, (1.5, 8.5), 0.1),
    Item("work", "N", "摘む人の数", 6, "人", 1, 40, (1, 20), 1),
    Item("work", "crate", "容器", "kg20", choices={"kg10": "10 kg の箱", "kg20": "20 kg の箱"}),
    Item("work", "walk", "歩く速さ", WALK0, "m/s", 0.1, 2, (0.5, 1.2), 0.01),
    Item("work", "u", "収穫速度の個人差（変動係数）", 0.10, "", 0, 0.5, (0, 0.2), 0.01),
    Item("transport", "way", "運搬手段", "hand", choices={k: v[2] for k, v in WAYS.items()}),
    Item("transport", "depot", "集荷拠点", "corner", choices={"corner": "隅に固定", "move": "0.5 ha ごとに移す"}),
    Item("transport", "R", "台数", 2, "台", 1, 40, (1, 20), 1),
    Item("transport", "kappa", "積載量", 2, "箱", 1, 20, (1, 9), 1),
    Item("transport", "speed", "走行速度", 0.5, "m/s", 0.05, 3, (0.3, 1.0), 0.05),
    Item("transport", "mech_s", "機構が 1 箱を 1 回扱う時間", 20.0, "s", 1, 300, (10, 40), 1),
    Item("cost", "wage", "賃金", P.WAGE, "円/h", 0, 100000, None, 1),
    Item("cost", "fee_robot", "ロボット・遠隔操作の運搬車の料金", None, "円/台・h", 0, 1000000, None, 10,
         help="空のままなら、費用は「未入力」。許容利用料金は出ます"),
    Item("cost", "fee_cart", "運転する運搬車の料金", 0.0, "円/台・h", 0, 1000000, None, 10),
    Item("cost", "fee_handcart", "手押しの運搬車の料金", 0.0, "円/台・h", 0, 1000000, None, 1),
    Item("limits", "due_h", "完了時間の線", P.CENTER[0], "h", 0.1, 10000, None, 1),
    Item("limits", "hold_h", "箱が拠点に着くまでの線", P.CENTER[1], "h", 0.05, 1000, None, 0.5),
    Item("limits", "wait_s", "頼んだ箱の待ちの線（人が積む形）", 30.0, "s", 0, 36000, None, 5),
    Item("sim", "body", "混雑（乗り物の幅）", "", choices=BODIES),
    Item("sim", "rep", "乱数の回", 0, "", 0, 1000, None, 1, help="人ごとの収穫速度の引きが変わる"),
)
GROUPS = {"field": "圃場", "work": "作業", "transport": "運搬", "cost": "費用", "limits": "守る線", "sim": "シミュレーション"}
BY_KEY = {i.key: i for i in ITEMS}
COST_KEYS = tuple(i.key for i in ITEMS if i.group in ("cost", "limits"))    # シミュレーションの結果に効かない項目


def _field(i: Item) -> tuple:
    if i.choices is not None:
        return str, PField(default=i.default)
    kind = int if isinstance(i.default, int) else float
    return (kind | None if i.default is None else kind,
            PField(default=i.default, ge=i.lo, le=i.hi, allow_inf_nan=None if kind is int else False))


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


Spec = create_model("Spec", __base__=_Base, name=(str, PField(default="設計 1", max_length=60)),
                    **{i.key: _field(i) for i in ITEMS})


class BadInput(ValueError):
    """画面に理由を出す入力の誤り。"""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__(" / ".join(reasons))
        self.reasons = reasons


def _say(e: dict) -> str:
    key = str(e["loc"][0]) if e["loc"] else ""
    i, kind = BY_KEY.get(key), e["type"]
    if kind == "extra_forbidden":
        return f"知らない項目です: {key}"
    label = i.label if i else {"name": "設計の名前"}.get(key, key)
    if kind in ("greater_than_equal", "less_than_equal") and i:
        return f"{label}は {i.lo:g}〜{i.hi:g} {i.unit} で入れてください".replace("  ", " ")
    if e.get("input") is None or e.get("input") == "":
        return f"{label}を入れてください"
    if kind == "string_too_long":
        return f"{label}が長すぎます（60 文字まで）"
    if kind == "int_from_float":
        return f"{label}は整数で入れてください"
    return f"{label}の値を読めません"


def parse(raw: object):
    """画面・YAML の値 → Spec。だめなら BadInput。"""
    if not isinstance(raw, dict):
        raise BadInput(["項目と値の組になっていません"])
    try:
        s = Spec(**{str(k): v for k, v in raw.items()})
    except ValidationError as e:
        raise BadInput([_say(x) for x in e.errors()]) from None
    bad = [f"{i.label}の選び方が違います: {getattr(s, i.key)}" for i in ITEMS
           if i.choices is not None and getattr(s, i.key) not in i.choices]
    if bad:
        raise BadInput(bad)
    return s


# ===== 芯の型へ =====
def farm(s) -> A.Farm:
    return A.Farm("fit", s.W, s.H, s.training, s.spacing, s.yield_x, s.rate)


def robots(s) -> int:
    """台数。自分で運ぶ・手押しは 0、運搬車は 1、追従は人数と同じに決まる（run_final_a.designs と同じ）。"""
    way = WAYS[s.way][0]
    if way.startswith("self") or way == "handcart":
        return 0
    return 1 if way in A.CARTS else s.N if way.startswith("follow") else s.R


def design(s) -> A.Design:
    return A.Design(WAYS[s.way][0], s.crate, s.N, robots(s), s.depot)


def var(s) -> A.Var:
    body = "" if WAYS[s.way][0] in A.CARTS else s.body                     # 運搬車は、いつも混雑ありで回る
    return A.Var("app", rep=s.rep, body=body, kappa=s.kappa, speed=s.speed, mech_s=s.mech_s,
                 walk=0.0 if s.walk == WALK0 else s.walk, u=s.u)


def has_traffic() -> bool:
    """混雑の設定ファイルが在るか。"""
    return (ROOT / "params" / "cea15_traffic" / "setup.yaml").is_file()


def unused(s) -> dict[str, str]:
    """この運搬手段で使わない欄 → 理由。"""
    way, out = WAYS[s.way][0], {}
    if way.startswith("self") or way == "handcart":
        out["R"] = "摘む人 1 人に 1 台で計算します" if way == "handcart" else "ロボットを使わない形です"
        out["speed"] = "ロボットを使わない形です"
    elif way in A.CARTS:
        out["R"] = "運転する運搬車は 1 台で計算します"
    elif way.startswith("follow"):
        out["R"] = "追従ロボットは、摘む人と同じ台数で計算します"
    if way.startswith("self"):
        out["kappa"] = "1 回に 2 箱です" if way == "self2" else "1 回に 1 箱です"
    elif way == "handcart":
        out["kappa"] = "10 kg は 5 箱、20 kg は 4 箱に決まっています"
    elif way in A.CARTS:
        out["kappa"] = "10 kg は 10 箱、20 kg は 5 箱に決まっています"
    if way not in ("mech", "follow_f2"):
        out["mech_s"] = "機構を使わない形です"
    if way in A.CARTS:
        out["body"] = "運転する運搬車は、いつも混雑ありで計算します"
    elif not has_traffic():
        out["body"] = "混雑の設定ファイル（params/cea15_traffic）が無いので使えません"
    return out


def blockers(s) -> list[str]:
    """数理モデルもシミュレーションも計算しない組み合わせの理由。"""
    f, d, out = farm(s), design(s), []
    if s.W < s.spacing:
        out.append("区画の幅が畝間より狭く、畝を置けません")
    if d.way in ("hand", "mech") and d.R > d.N:
        out.append("台数は、摘む人の数以下にしてください（この範囲だけを扱います）")
    if d.way == "self2" and s.crate != "kg10":
        out.append("2 箱ずつ持つ形は、10 kg の箱だけです")
    if d.depot == "move" and f.W * f.H < A.MOVE_FROM_M2:
        out.append("拠点を移す形は、1 ha 以上の区画だけです（小さい区画には移す先がありません）")
    if d.depot == "move" and d.way in A.CARTS:
        out.append("運転する運搬車は、隅に固定した拠点だけを扱います")
    if d.way in A.CARTS and s.training != "vsp" and s.spacing < A.CART_MIN_M:
        out.append(f"棚の畝間が {A.CART_MIN_M:g} m より狭いと、運転する運搬車は摘む人の横を通れません")
    return out


def sim_blockers(s) -> list[str]:
    """シミュレーションだけができない理由。"""
    d, v = design(s), var(s)
    if v.body and not has_traffic():
        return [unused(s)["body"]]
    if v.body == "w132" and d.way == "mech" and s.spacing < 2.5:
        return ["幅 1.32 m の機体は、畝間 2.5 m 未満では、畝に置いた箱の横を通れません"]
    return []


def out_of_fit(s) -> list[str]:
    """式の係数を合わせた計算の範囲から外れた項目（この運搬手段で使う物だけ）。"""
    skip, out = unused(s), []
    for i in ITEMS:
        lim = SPACING_FIT[s.training] if i.key == "spacing" else i.fit
        v = getattr(s, i.key)
        if lim and i.key not in skip and not lim[0] - 1e-9 <= v <= lim[1] + 1e-9:
            out.append(f"{i.label} {v:g} {i.unit}（合わせた範囲 {lim[0]:g}〜{lim[1]:g}）".replace(" （", "（"))
    return out


# ===== YAML =====
class _Loader(yaml.SafeLoader):
    """同じ項目が 2 回あれば止める。"""


def _once(loader: _Loader, node: yaml.MappingNode, deep: bool = False) -> dict:
    keys = [loader.construct_object(k, deep=True) for k, _ in node.value]
    for k in keys:
        if keys.count(k) > 1:
            raise BadInput([f"同じ項目が 2 回あります: {k}"])
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _once)


def to_yaml(s) -> str:
    tree: dict = {"name": s.name}
    for i in ITEMS:
        tree.setdefault(i.group, {})[i.key] = getattr(s, i.key)
    return "# 操作画面の入力（単位は画面と同じ）\n" + yaml.safe_dump(tree, allow_unicode=True, sort_keys=False)


def from_yaml(text: str) -> tuple[object, list[str]]:
    """YAML → (Spec, 書かれていないので既定の値にした項目)。"""
    try:
        tree = yaml.load(text, _Loader)              # noqa: S506  （SafeLoader の派生）
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise BadInput(["YAML を読めません" + (f"（{mark.line + 1} 行め）" if mark else "")]) from None
    except (TypeError, ValueError, RecursionError) as e:
        raise BadInput(e.reasons if isinstance(e, BadInput) else ["YAML を読めません"]) from None
    if not isinstance(tree, dict):
        raise BadInput(["項目と値の組になっていません"])
    flat: dict = {}
    for g, sub in tree.items():
        if g == "name":
            flat["name"] = sub
        elif g not in GROUPS:
            raise BadInput([f"知らないまとまりです: {g}"])
        elif not isinstance(sub, dict):
            raise BadInput([f"{GROUPS[g]}（{g}）の中身がありません"])
        else:
            wrong = [k for k in sub if k not in BY_KEY or BY_KEY[k].group != g]
            if wrong:
                raise BadInput([f"{g} に知らない項目があります: {k}" for k in wrong])
            flat |= sub
    return parse(flat), [i.label for i in ITEMS if i.key not in flat]
