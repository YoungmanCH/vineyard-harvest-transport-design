"""実験 4（機械の性能）の回し直しと、設計マップの格子（計画書 3.25）。回すコードは run_final_a.run_one のまま（シミュレーターは変えない）。
  ① run_final_a.table("machine")・table("narrow") をそのまま（番号も種も同じ）。かたまりの名前は machine_NNNNNN・narrow_NNNNNN
  ② 走行 0.3・0.5・1.0・1.5 m/s × 積載 1〜10 箱 × hand・mech（6 圃場 rep_farms(SMALL, TWO)・8 人・20 kg・隅・混雑なし・台数 1・2・3・5・8）
  ④ mech だけ: 機構の荷役 5・10・20・30・40 s × 収穫速度 1.5・3.5・8.5 箱/h（同じ 6 圃場の形・8 人・20 kg・隅・混雑なし・台数 1・2・3・5・8）
  ②④は実験 4 と同じ Var("machine", …) で作り、①に在る条件（圃場・設計・変える値が全部同じ。種も同じになる）は除く。②と④の重なりも 1 度だけ。かたまりの名前は grid_NNNNNN（行の exp の欄は machine、番号 i は②④の中の通し）
反復は 3。1 本の計算の上限は run_final_a.WALL_S（超えた本は ok=0・error に わけ が入り、かたまりの log の not_ok に数えられる）。
run_chunk・go は records/new_run/run_new.py（3.19）の写し。公開リポジトリの写しの中で動かす（台の上では run_theory.py の名前で置く）。
  python run_exp4.py count                        本数と見込みを数えるだけ
  python run_exp4.py run <並列> <台の番号> <台数>   本番。results/theory/<名前>.jsonl を書く。済んだかたまりは飛ばす
  python run_exp4.py try <並列>                    試し（各部の、見込みがいちばん軽いかたまりを 2 つずつ。名前は try_<名前>）
"""
import dataclasses, json, logging, os, sys, time
sys.path.insert(0, os.getcwd())
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import run_final_a as A

RS, KS, VS, MS, REPS = (1, 2, 3, 5, 8), tuple(range(1, 11)), (0.3, 0.5, 1.0, 1.5), (5.0, 10.0, 20.0, 30.0, 40.0), 3
OUT = Path(os.environ.get("THEORY_OUT", "results/theory"))


def grid_conditions() -> tuple:
    """②と④の条件（runs() を通る物）。返すのは (②, ④)。重なりは除いていない。"""
    f6 = A.rep_farms(A.SMALL, A.TWO)
    ds = [A.Design(w, "kg20", 8, r, "corner") for w in ("hand", "mech") for r in RS]
    two = [(f, d, A.Var("machine", kappa=k, speed=v)) for f in f6 for d in ds for k in KS for v in VS]
    four = [(A.Farm("fit", f.W, f.H, f.training, f.spacing, 1.0, p), d, A.Var("machine", mech_s=s))
            for p in A.RATE["fit"] for f in f6 for d in ds if d.way == "mech" for s in MS]
    return [x for x in two if A.runs(*x)], [x for x in four if A.runs(*x)]


def grid_table() -> list:
    """②④のうち①に無い条件 × 反復。番号は 0 から、同じ条件を続けて並べる（run_final_a.table と同じ並べ方）。"""
    old = {(f, d, dataclasses.replace(v, rep=0)) for i, f, d, v in A.table("machine")}
    two, four = grid_conditions()
    new = [x for x in dict.fromkeys(two + four) if x not in old]
    return [(i, *x) for i, x in enumerate((f, d, dataclasses.replace(v, rep=k)) for f, d, v in new for k in range(REPS))]


def todo() -> list:
    """①（machine・narrow）と②④のかたまりを、見込みの重い順に 1 列に並べる（長い本を先に始める）。どの台も、同じ列から 1 つおきに取る。"""
    cs = A.chunks(A.table("machine")) + A.chunks(A.table("narrow")) + [(f"grid_{c[0][0]:06d}", c) for _, c in A.chunks(grid_table())]
    return sorted(cs, key=lambda c: (-sum(A.cost_s(*t[1:]) for t in c[1]), c[0]))


def run_chunk(name: str, trials: list) -> tuple:
    rows = [A.run_one(*t) for t in trials]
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
    mode = sys.argv[1]
    if mode == "count":
        two, four = grid_conditions(); old = {(f, d, dataclasses.replace(v, rep=0)) for i, f, d, v in A.table("machine")}
        logging.info("② conditions %d (in ① %d)  ④ conditions %d (in ① %d)  ②∩④ %d", len(two), sum(x in old for x in two), len(four), sum(x in old for x in four), len(set(two) & set(four)))
        for name, t in (("machine", A.table("machine")), ("narrow", A.table("narrow")), ("grid", grid_table())):
            jam = [x for x in t if x[3].body]
            logging.info("%s conditions %d trials %d (jam %d) cost_h %.1f max_s %.0f chunks %d ways %s", name, len(t) // REPS, len(t), len(jam), sum(A.cost_s(*x[1:]) for x in t) / 3600.0,
                         max(A.cost_s(*x[1:]) for x in t), len(A.chunks(t)), {w: sum(x[2].way == w for x in t) for w in ("hand", "mech")})
        cs = todo(); n = sum(len(c[1]) for c in cs)
        logging.info("all trials %d chunks %d unique names %d first %s last %s WALL_S %d", n, len(cs), len({c[0] for c in cs}), cs[0][0], cs[-1][0], A.WALL_S)
    elif mode == "run":
        workers, me, groups = map(int, sys.argv[2:5])
        go(workers, todo()[me::groups])
    elif mode == "try":
        cs = todo()[::-1]
        go(int(sys.argv[2]), [(f"try_{n}", c) for p in ("machine_", "narrow_", "grid_") for n, c in [x for x in cs if x[0].startswith(p)][:2]])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
