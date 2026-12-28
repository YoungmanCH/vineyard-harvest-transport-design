"""最終実験: 回し直し（計画書 22-final の §5.2「回し直しの決まり」）。

直す前のコードで回した本のうち、直しで結果が変わり得る物と、詰まった本だけを、同じ条件・同じ種で回し直す。書き出しは results/final_a/redo_<元の
かたまりの名前>.jsonl で、後で、同じ実験・同じ番号の行を差し替える（merge）。担当 5 の、時間の上限で切れた残りのかたまりも、一緒に回す。

  python run_final_redo.py count [詰まった本の一覧.json]
  python run_final_redo.py run <並列> [詰まった本の一覧.json]
  python run_final_redo.py long <並列> <一覧のフォルダ>     打ち切った本だけを、上限を延ばして回す
  python run_final_redo.py merge <元の結果のフォルダ…> <書き出すフォルダ>          全部の表
  python run_final_redo.py merge_first <元の結果のフォルダ…> <書き出すフォルダ>    先に回す 6 つの表だけ
"""
from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run_final_a as A
import run_final_extra as X

OLD, GROUPS, REST = (0, 1, 5), 10, 5                   # F31 の前のコードで始めた担当分、担当分の数、残りを回す担当分


def todo(jams: set[tuple[str, int]]) -> list[tuple[str, list[A.Trial]]]:
    """(1) 担当 OLD の cart_near の全部 (2) 詰まった本 (3) 担当 REST の、結果のファイルが無いかたまり。"""
    out, found = [], set()
    for m in range(GROUPS):
        for name, trials in X.all_queue(m, GROUPS):
            hit = [t for t in trials if (m in OLD and t[2].way == "cart_near") or (t[3].exp, t[0]) in jams]
            found |= {(t[3].exp, t[0]) for t in hit}
            if m == REST and not (A.OUT / f"{name}.jsonl").exists():
                out.append((name, trials))             # まだ回していないかたまりは、丸ごと
            elif hit:
                out.append((f"redo_{name}", hit))
    if jams - found:
        raise SystemExit(f"表に無い番号: {sorted(jams - found)}")
    return X.order(out)


LONG_S = 50400                                         # 打ち切った本の、1 本の計算の上限 [s]（計画書 5.2）


def long_one(name: str, trial: A.Trial) -> tuple[int, int]:
    A.WALL_S = LONG_S                                  # 子のプロセスの中で替える
    return A.run_chunk(name, [trial])


def long_go(workers: int, lists: Path) -> None:
    """lists/*.json（[実験, 番号] の並び）に届いた本を順に回す。lists/END があり、全部終わったら終わる。"""
    A.OUT.mkdir(parents=True, exist_ok=True)
    every = {(t[3].exp, t[0]): t for m in range(GROUPS) for _, trials in X.all_queue(m, GROUPS) for t in trials}
    seen: dict = {}
    with ProcessPoolExecutor(workers) as ex:
        while True:
            end = (lists / "END").exists()
            for p in sorted(lists.glob("*.json")):
                for e, i in json.loads(p.read_text()):
                    name = f"long_{e}_{i:06d}"
                    if name not in seen:
                        seen[name] = None if (A.OUT / f"{name}.jsonl").exists() else ex.submit(long_one, name, every[e, i])
            live = [j for j in seen.values() if j]
            logging.info("%s 本 %d 済み %d だめ %d", time.strftime("%H:%M:%S"), len(seen), len(seen) - len(live) + sum(j.done() for j in live), sum(j.result()[1] for j in live if j.done()))
            if end and all(j.done() for j in live):
                return
            time.sleep(60)


def merge(folders: list[Path], out: Path, exps: tuple[str, ...] | None = None) -> None:
    """元の行を、回し直した行で差し替えて、実験ごとに 1 つのファイルに書く。番号の重なりと、元に無い回し直しがあれば止まる。"""
    late: set = set()                                      # long_ の番号。打ち切りを待たずに移した本は、元の行が無い
    old: dict = {}
    new: dict = {}
    for folder in folders:
        for p in sorted(folder.glob("*.jsonl")):
            if p.name.startswith("try_") or (exps and p.name.removeprefix("redo_").removeprefix("long_").rsplit("_", 1)[0] not in exps):
                continue
            book = new if p.name.startswith(("redo_", "long_")) else old
            for line in p.open():
                r = json.loads(line)
                if (r["exp"], r["i"]) in book:
                    raise SystemExit(f"同じ番号が 2 回: {r['exp']} {r['i']} {p}")
                book[r["exp"], r["i"]] = line
                if p.name.startswith("long_"):
                    late.add((r["exp"], r["i"]))
    if lost := set(new) - set(old) - late:
        raise SystemExit(f"元に無い回し直し: {len(lost)} 本")
    old.update(new)
    out.mkdir(parents=True)
    for e in sorted({e for e, _ in old}):
        (out / f"{e}_000000.jsonl").write_text("".join(old[k] for k in sorted(k for k in old if k[0] == e)))
    logging.info("全部 %d 本、差し替え %d 本", len(old), len(new))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mode = sys.argv[1]
    if mode in ("merge", "merge_first"):
        merge([Path(p) for p in sys.argv[2:-1]], Path(sys.argv[-1]), X.FIRST if mode == "merge_first" else None)
        return
    if mode == "long":
        long_go(int(sys.argv[2]), Path(sys.argv[3]))
        return
    path = sys.argv[3 if mode == "run" else 2:]
    work = todo({(e, i) for e, i in json.loads(Path(path[0]).read_text())} if path else set())
    if mode == "run":
        A.go(int(sys.argv[2]), work)
    elif mode == "count":
        logging.info("かたまり %d 本 %d 見込み %.0f 時間", len(work), sum(len(t) for _, t in work), sum(A.cost_s(*t[1:]) for _, ts in work for t in ts) / 3600.0)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
