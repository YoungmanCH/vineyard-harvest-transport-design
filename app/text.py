"""画面の文。全部を static/text.json の 1 つの表に置く。言葉を足す時は、languages に 1 つ、text の各行に 1 列を足す。

Python の側は、文そのものでなく「文の番号と値」（msg）を返し、画面が、選ばれた言葉の文にする。
"""
from __future__ import annotations

import json
import os
import re

from . import ROOT

TABLE: dict = json.loads((ROOT / "app" / "static" / "text.json").read_text(encoding="utf-8"))
LANGS, TEXT = tuple(TABLE["languages"]), TABLE["text"]


def msg(code: str, **args: object) -> dict:
    return {"code": code, "args": args}


def say(m: dict, lang: str) -> str:
    """msg → 文（画面の app.js の t と同じ決まり）。起動の命令とテストが使う。"""
    def put(x: re.Match) -> str:
        v = m["args"].get(x[1], "")
        return say(v, lang) if isinstance(v, dict) else f"{v:g}" if isinstance(v, float) else str(v)
    return re.sub(" {2,}", " ", re.sub(r"\{(\w+)\}", put, TEXT[m["code"]][lang]))


def terminal_lang() -> str:
    """起動した窓の言葉。日本語なら日本語、ほかは英語。"""
    code = next((v for k in ("LC_ALL", "LC_MESSAGES", "LANG") if (v := os.environ.get(k))), "")
    return next((x for x in LANGS if code.lower().startswith(x)), "en")
