"""入力の項目・範囲と、YAML の読み書き。画面の欄も、ここの表から作る。"""
from __future__ import annotations

import json
from dataclasses import dataclass

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, create_model
from pydantic import Field as PField

from . import ROOT  # noqa: F401  （import の道を通す）
from .text import msg
import pick6 as P
import run_final_a as A

WAYS = {                       # 画面の運搬手段 → (芯の運び方, pick6 の種類)
    "self1": ("self1", "self"), "self2": ("self2", "self"), "handcart": ("handcart", "handcart"),
    "cart_wait": ("cart_wait", "cart"), "cart_near": ("cart_near", "cart"), "remote": ("hand", "remote"),
    "follow_f1": ("follow_f1", "follow"), "follow_f2": ("follow_f2", "follow"), "hand": ("hand", "hand"), "mech": ("mech", "mech"),
}
ROBOT_KINDS = ("remote", "follow", "hand", "mech")       # 許容利用料金を出す種類
SPACING_FIT = {"vsp": (2.0, 3.5), "overhead": (2.5, 6.0), "overhead_nocross": (2.5, 6.0)}
WALK0 = 0.79                                             # もとの設定の歩く速さ [m/s]


@dataclass(frozen=True)
class Item:
    """入力の 1 項目。名前は text.json の item.<key>、説明は help.<key>、選び肢は choice.<key>.<値>。"""
    group: str
    key: str
    default: object
    unit: str = "none"                       # text.json の unit.<unit>
    lo: float = 0.0                          # 受け付ける範囲
    hi: float = 0.0
    fit: tuple[float, float] | None = None   # 式の係数を合わせた計算で使った範囲
    step: float = 0.0
    choices: tuple[str, ...] | None = None

    @property
    def label(self) -> dict:
        return msg(f"item.{self.key}")


ITEMS = (
    Item("field", "W", 100.0, "m", 5, 1000, (40, 200), 5),
    Item("field", "H", 50.0, "m", 5, 500, (25, 150), 5),
    Item("field", "training", "overhead", choices=("overhead", "overhead_nocross", "vsp")),
    Item("field", "spacing", 4.0, "m", 1, 12, None, 0.1),
    Item("field", "yield_x", 1.0, "times", 0.1, 5, (0.6, 1.6), 0.1),
    Item("work", "rate", 3.5, "crates_h", 0.2, 30, (1.5, 8.5), 0.1),
    Item("work", "N", 6, "people", 1, 40, (1, 20), 1),
    Item("work", "crate", "kg20", choices=("kg10", "kg20")),
    Item("work", "walk", WALK0, "ms", 0.1, 2, (0.5, 1.2), 0.01),
    Item("work", "u", 0.10, "none", 0, 0.5, (0, 0.2), 0.01),
    Item("transport", "way", "hand", choices=tuple(WAYS)),
    Item("transport", "depot", "corner", choices=("corner", "move")),
    Item("transport", "R", 2, "machines", 1, 40, (1, 20), 1),
    Item("transport", "kappa", 2, "crates", 1, 20, (1, 9), 1),
    Item("transport", "speed", 0.5, "ms", 0.05, 3, (0.3, 1.0), 0.05),
    Item("transport", "mech_s", 20.0, "s", 1, 300, (10, 40), 1),
    Item("cost", "wage", P.WAGE, "yen_h", 0, 100000, None, 1),
    Item("cost", "fee_robot", None, "yen_machine_h", 0, 1000000, None, 10),
    Item("cost", "fee_cart", 0.0, "yen_machine_h", 0, 1000000, None, 10),
    Item("cost", "fee_handcart", 0.0, "yen_machine_h", 0, 1000000, None, 1),
    Item("limits", "due_h", P.CENTER[0], "h", 0.1, 10000, None, 1),
    Item("limits", "hold_h", P.CENTER[1], "h", 0.05, 1000, None, 0.5),
    Item("limits", "wait_s", 30.0, "s", 0, 36000, None, 5),
    Item("sim", "body", "", choices=("", "w038", "w060", "w132", "big")),
    Item("sim", "rep", 0, "none", 0, 1000, None, 1),
)
GROUPS = tuple(dict.fromkeys(i.group for i in ITEMS))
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


Spec = create_model("Spec", __base__=_Base, name=(str, PField(default="D1", max_length=60)),
                    **{i.key: _field(i) for i in ITEMS})


class BadInput(ValueError):
    """画面に理由を出す入力の誤り。reasons は msg の並び。"""

    def __init__(self, *reasons: dict) -> None:
        super().__init__(json.dumps(reasons, ensure_ascii=False))
        self.reasons = list(reasons)


def _say(e: dict) -> dict:
    key = str(e["loc"][0]) if e["loc"] else ""
    i, kind = BY_KEY.get(key), e["type"]
    if kind == "extra_forbidden":
        return msg("error.unknown_item", key=key)
    label = i.label if i else msg("design.name")
    if kind in ("greater_than_equal", "less_than_equal") and i:
        return msg("error.range", label=label, lo=i.lo, hi=i.hi, unit=msg(f"unit.{i.unit}"))
    if e.get("input") is None or e.get("input") == "":
        return msg("error.empty", label=label)
    if kind == "string_too_long":
        return msg("error.long", label=label)
    if kind == "int_from_float":
        return msg("error.integer", label=label)
    return msg("error.unreadable", label=label)


def parse(raw: object):
    """画面・YAML の値 → Spec。だめなら BadInput。"""
    if not isinstance(raw, dict):
        raise BadInput(msg("error.no_map"))
    try:
        s = Spec(**{str(k): v for k, v in raw.items()})
    except ValidationError as e:
        raise BadInput(*(_say(x) for x in e.errors())) from None
    bad = [msg("error.choice", label=i.label, value=getattr(s, i.key)[:60]) for i in ITEMS
           if i.choices is not None and getattr(s, i.key) not in i.choices]
    if bad:
        raise BadInput(*bad)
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


def unused(s) -> dict[str, dict]:
    """この運搬手段で使わない欄 → 理由。"""
    way, out = WAYS[s.way][0], {}
    if way.startswith("self") or way == "handcart":
        out["R"] = "handcart_n" if way == "handcart" else "no_robot"
        out["speed"] = "no_robot"
    elif way in A.CARTS:
        out["R"] = "one_cart"
    elif way.startswith("follow"):
        out["R"] = "follow_n"
    if way.startswith("self"):
        out["kappa"] = "two_crates" if way == "self2" else "one_crate"
    elif way == "handcart":
        out["kappa"] = "handcart_load"
    elif way in A.CARTS:
        out["kappa"] = "cart_load"
    if way not in ("mech", "follow_f2"):
        out["mech_s"] = "no_mech"
    if way in A.CARTS:
        out["body"] = "cart_jam"
    elif not has_traffic():
        out["body"] = "no_traffic"
    return {k: msg(f"unused.{v}") for k, v in out.items()}


def blockers(s) -> list[dict]:
    """数理モデルもシミュレーションも計算しない組み合わせの理由。"""
    f, d, out = farm(s), design(s), []
    if s.W < s.spacing:
        out.append(msg("block.no_row"))
    if d.way in ("hand", "mech") and d.R > d.N:
        out.append(msg("block.many_machines"))
    if d.way == "self2" and s.crate != "kg10":
        out.append(msg("block.self2_crate"))
    if d.depot == "move" and f.W * f.H < A.MOVE_FROM_M2:
        out.append(msg("block.small_move"))
    if d.depot == "move" and d.way in A.CARTS:
        out.append(msg("block.cart_move"))
    if d.way in A.CARTS and s.training != "vsp" and s.spacing < A.CART_MIN_M:
        out.append(msg("block.cart_narrow", m=A.CART_MIN_M))
    return out


def sim_blockers(s) -> list[dict]:
    """シミュレーションだけができない理由。"""
    d, v = design(s), var(s)
    if v.body and not has_traffic():
        return [unused(s)["body"]]
    if v.body == "w132" and d.way == "mech" and s.spacing < 2.5:
        return [msg("block.wide_mech")]
    if v.body and d.way == "handcart" and d.depot == "move":
        return [msg("block.handcart_move_jam")]
    return []


def out_of_fit(s) -> list[dict]:
    """式の係数を合わせた計算の範囲から外れた項目（この運搬手段で使う物だけ）。"""
    skip, out = unused(s), []
    for i in ITEMS:
        lim = SPACING_FIT[s.training] if i.key == "spacing" else i.fit
        v = getattr(s, i.key)
        if lim and i.key not in skip and not lim[0] - 1e-9 <= v <= lim[1] + 1e-9:
            out.append(msg("fit.out", label=i.label, value=v, unit=msg(f"unit.{i.unit}"), lo=lim[0], hi=lim[1]))
    return out


# ===== YAML =====
class _Loader(yaml.SafeLoader):
    """同じ項目が 2 回あれば止める。"""


def _once(loader: _Loader, node: yaml.MappingNode, deep: bool = False) -> dict:
    keys = [loader.construct_object(k, deep=True) for k, _ in node.value]
    for k in keys:
        if keys.count(k) > 1:
            raise BadInput(msg("error.twice", key=str(k)[:60]))
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _once)


def to_yaml(s) -> str:
    """選んだ言葉によらず、同じ中身を書く。"""
    tree: dict = {"name": s.name}
    for i in ITEMS:
        tree.setdefault(i.group, {})[i.key] = getattr(s, i.key)
    return "# vineyard-harvest-transport-design: input of the app\n" + yaml.safe_dump(tree, allow_unicode=True, sort_keys=False)


def from_yaml(text: str) -> tuple[object, list[str]]:
    """YAML → (Spec, 書かれていないので既定の値にした項目の key)。"""
    try:
        tree = yaml.load(text, _Loader)              # noqa: S506  （SafeLoader の派生）
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise BadInput(msg("error.yaml_line", line=mark.line + 1) if mark else msg("error.yaml")) from None
    except BadInput:
        raise
    except (TypeError, ValueError, RecursionError):
        raise BadInput(msg("error.yaml")) from None
    if not isinstance(tree, dict):
        raise BadInput(msg("error.no_map"))
    flat: dict = {}
    for g, sub in tree.items():
        if g == "name":
            flat["name"] = sub
        elif g not in GROUPS:
            raise BadInput(msg("error.unknown_group", key=str(g)[:60]))
        elif not isinstance(sub, dict):
            raise BadInput(msg("error.empty_group", group=msg(f"group.{g}"), key=g))
        else:
            wrong = [k for k in sub if k not in BY_KEY or BY_KEY[k].group != g]
            if wrong:
                raise BadInput(*(msg("error.unknown_in_group", group=msg(f"group.{g}"), key=str(k)[:60]) for k in wrong))
            flat |= sub
    return parse(flat), [i.key for i in ITEMS if i.key not in flat]
