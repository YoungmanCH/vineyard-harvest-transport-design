"""論文の実験 1（数理モデルの検証）のシミュレーション。検証用の 72 圃場で、全部の設計を、混雑なしで 3 回ずつ（乱数の種を替える）。
圃場: 区画 4 つ（0.52・0.77・1.52・2.64 ha）× 仕立てと畝間 6 つ × 収穫速度 3 つ。収量は 2 つの値を交互に当てる。設計と回し方は run_final_a.py のまま。
  python run_validation.py count                        条件の数と見込みの計算時間を数えるだけ（回さない）
  python run_validation.py run <並列> <機体の番号> <機体の数>   results/validation/<名前>.jsonl を書く（1 条件 1 行）。済んだかたまりは飛ばす
  python run_validation.py try <並列>                    試し（1 回めの 1 圃場だけ。名前は try_new0_NNNNNN）
採点は model/validate.py。
"""
import json, logging, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import run_final_a as A

PLOTS = ((80.0, 65.0), (140.0, 55.0), (105.0, 145.0), (170.0, 155.0))          # 0.52・0.77・1.52・2.64 ha
KINDS = (("overhead", 3.3), ("overhead", 4.8), ("overhead_nocross", 3.3), ("overhead_nocross", 4.8), ("vsp", 2.4), ("vsp", 3.1))
YIELDS, RATES, REPS = (0.9, 1.3), (2.8, 4.0, 7.5), 3
OUT = Path(os.environ.get("VALIDATION_OUT", "results/validation"))


def farms() -> list:
    """区画 4 × 仕立てと畝間 6 × 収穫速度 3 の 72 通り。収量は、3 つの番号の和の偶奇で 2 つの値を交互に当てる（どの項目の水準でも半々）。"""
    return [A.Farm("new", w, h, tr, s, YIELDS[(a + b + c) % 2], p)
            for a, (w, h) in enumerate(PLOTS) for b, (tr, s) in enumerate(KINDS) for c, p in enumerate(RATES)]


def trials(rep: int) -> list:
    """rep 回めの条件の並び（番号, 圃場, 設計, 条件）。番号は 3 回で同じ並び。表の名前は new0・new1・new2。"""
    one = [(f, d, v) for f in farms() for d in A.designs() for v in A.loads(d, A.Var(f"new{rep}", rep)) if A.runs(f, d, v)]
    return [(i, *x) for i, x in enumerate(one)]


def by_farm(ts: list, seed: int) -> list:
    """圃場の順を、種を決めて混ぜる（途中で止まっても、済んだ圃場が偏らない）。圃場の中の順は変えない。"""
    fs = list(dict.fromkeys(t[1] for t in ts))
    random.Random(seed).shuffle(fs)
    rank = {f: k for k, f in enumerate(fs)}
    return sorted(ts, key=lambda t: (rank[t[1]], t[0]))


def todo() -> list:
    """1 回めの全部、2 回めの全部、3 回めの全部の順。どの機体も、同じ順の列から 1 つおきに取る。"""
    return [c for r in range(REPS) for c in A.chunks(by_farm(trials(r), 1))]


def run_chunk(name: str, ts: list) -> tuple:
    rows = [A.run_one(*t) for t in ts]
    tmp = OUT / f"{name}.{os.getpid()}.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, OUT / f"{name}.jsonl")
    return len(rows), sum(1 - r["ok"] for r in rows)


def go(workers: int, chunks: list) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    left = [c for c in chunks if not (OUT / f"{c[0]}.jsonl").exists()]
    logging.info("chunks: %d (left %d)", len(chunks), len(left))
    n = bad = 0
    with ProcessPoolExecutor(workers) as ex:
        for k, job in enumerate(as_completed([ex.submit(run_chunk, *c) for c in left]), 1):
            a, b = job.result()
            n, bad = n + a, bad + b
            if k % 20 == 0 or k == len(left):
                logging.info("%s chunks %d/%d trials %d not_ok %d", time.strftime("%H:%M:%S"), k, len(left), n, bad)
    logging.info("DONE")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "count":
        for r in range(REPS):
            mine = trials(r)
            logging.info("new%d farms %d trials %d cost_h %.0f chunks %d max_s %.0f seeds %d", r, len({t[1] for t in mine}), len(mine),
                         sum(A.cost_s(*t[1:]) for t in mine) / 3600.0, len(A.chunks(by_farm(mine, 1))), max(A.cost_s(*t[1:]) for t in mine),
                         len({A.seed_of(t[1], t[3]) for t in mine}))
        names = [c[0] for c in todo()]
        logging.info("all chunks %d unique names %d", len(names), len(set(names)))
    elif mode == "run":
        workers, me, groups = map(int, sys.argv[2:5])
        go(workers, todo()[me::groups])
    elif mode == "try":
        f0 = farms()[0]
        go(int(sys.argv[2]), [(f"try_{c[0]}", c[1]) for c in A.chunks([t for t in trials(0) if t[1] == f0])])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
