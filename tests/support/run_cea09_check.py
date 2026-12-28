"""cea09 の調査: 追従 F2 が畝に置いた箱を 1 箱ずつ調べ、場面を動画にする。計画は CEA/experiments/projects/09-assignment-follow/plan.md。

本番（run_cea09_assignment_follow.py）の指標を変えない。本番と同じ試行を同じ種で回し直し、指標が results/cea09_pair/runs.csv の
行と厳密に一致することを確かめてから、数える・描く。使い方は 4 つ。

  uv run python run_cea09_check.py count
      F2 の 90 試行を回し直し、箱を置く直前の、作業者と相手のロボットの状態を控える。results/cea09_pair/f2_drops.csv に書く。
  uv run python run_cea09_check.py scenes
      f2_drops.csv から、動画にする場面を計画書の決まりで選び、下の video・demo のコマンドを表示する（回さない）。
  uv run python run_cea09_check.py video --field M3R5 --training vsp --kappa 1 --rep 0 --window 1000 1900 --label drop_m3
      1 試行を記録付きで回し直し、時間窓を mp4 に描く。results/cea09_pair/check/<label>/ に書く。
      --method follow_f1 --replace-main を付けると、本番の動画（追従 F1）を、付いているロボットの色つきで作り直して置き換える。
  uv run python run_cea09_check.py demo
      「ロボットの戻りと満杯が同じ tick に重なる」場面を手で組んで動かし、mp4 に描く（本番の試行ではない）。
      この場面では、箱は置かれず、着いたロボットの荷台に載る（配車 policy.Follow._load_on_return）。
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import shutil
from dataclasses import asdict, fields
from pathlib import Path
from types import SimpleNamespace

from src.config.conditions import build_conditions
from src.config.loader import load_report, load_setup, load_training_specs
from src.config.schema import KappaReportSpec, VizCellSpec
from src.domain import geometry
from src.domain.models.field import Field
from src.experiment import kappa_viz, recording
from src.experiment.batch_rt import _sim_workers, rep_rows
from src.experiment.execution import imap_ordered
from src.experiment.kappa_sweep import base_name, grid_setup, tree_setup
from src.experiment.runner import expand_by_training
from src.sim_rt import agents, engine, runner
from src.sim_rt import kinematics as kin
from src.sim_rt.clock import Clock
from src.sim_rt.events import CrateEventRecorder
from src.sim_rt.kinematics import EPS
from src.sim_rt.metrics import Metrics, metrics
from src.sim_rt.policy import FollowDrop, get_policy
from src.sim_rt.recorder import FrameRecorder
from src.sim_rt.state import P, R, PickerRT, RobotRT, World
from src.sim_rt.trace import RtTrace

EXP = "cea09_pair"
METHOD = "follow_f2"
ROOT = Path(__file__).resolve().parent / "results" / EXP

DROP_COLS = ["cond", "training", "kappa", "R", "rep", "seed", "cid", "pid", "t_put", "t_load", "t_depot", "x", "y", "kg",
             "last", "robot_phase", "robot_has_target", "robot_busy_s", "robot_bins", "dist_m", "heading",
             "arrive_s", "fill_s", "wait_s", "same_tick", "kind"]
KINDS = ("same_tick", "soon", "near", "away")   # 置いた時のロボットの様子（look の kind）


def look(w: World, pid: int, phys, dt: float) -> dict:
    """箱を置く直前の、作業者 pid と相手のロボットの状態（読むだけ。世界は変えない）。

    呼ぶのは、配車（policy.Follow.dispatch）が agents.start_drop を呼ぶ直前。この時、作業者はこの tick の途中に箱を
    持って止まり、相手のロボットの相・位置は、前の tick の終わりのままである。
      since     : 箱ができた時刻から、tick の終わりまでの秒（agents.start_drop・start_load と同じ決め方）
      fill_s    : tick の頭から、箱ができた時刻までの秒 = dt − since
      heading   : ロボットが相手のそばへ戻る途中か（相が TO_PICKUP・畝の箱へ向かっていない・付いていない・出る印が無い）
      arrive_s  : 戻る途中のロボットが、tick の頭から、相手の手前 pickup_radius に着くまでの秒
                  = 荷役の残り ＋（道のり − pickup_radius）÷ 速さ（agents._escort の動き方と同じ式）
      same_tick : 戻る途中で、arrive_s ≤ fill_s。この tick の中で、箱ができるより前にロボットが着けた、ということ。
                  配車（policy.Follow._load_on_return）は、この時は置かずに、着いたロボットの荷台に載せる。だから、
                  置いた箱がここに入ることは無いはずである（見張り。入れば配車の誤り）。配車とは別の式で数える。
                  相手がこの tick に前の箱を置き終えたばかりの時（配車が置くと決めている場面）は、入れない。
      wait_s    : 戻る途中のロボットを、置かずに待ったとしたら、箱ができてから着くまでの秒 = arrive_s − fill_s
                  （負なら、ロボットが先。配車は、wait_s が置く時間より短ければ、置かずに待たせる）
      kind      : 置いた時のロボットの様子を 4 つに分ける。
                    same_tick … 上の same_tick（置かないはずの箱。0 でなければ配車の誤り）
                    soon      … 戻る途中で、置く時間（picker.drop_time）より短い待ちで着けた（置かないはずの箱。0 でなければ配車の誤り）
                    near      … 相手の前の箱を積み始めたばかり（AT_PICKUP）か、そこへ向かっていて（TO_PICKUP・行き先あり）、
                                手前 pickup_radius 以内にいる
                    away      … 上のどれでもない（拠点へ運んでいる・拠点にいる・遠くから戻る途中。満載で出たばかりの
                                ロボットは、そばにいても、ここに入る）
      last      : 摘む物がもう無い（その人の最後の箱。ふつうは端数の箱）
    """
    p, r = w.pickers[pid], w.robots[pid]
    new = p.cur_wait_s <= p.wait_tick_s + EPS
    since = p.wait_tick_s if new else 0.0
    dist = geometry.field_distance(r.pos, p.pos, w.field.H, w.vehicle_pitch)
    heading = r.phase is R.TO_PICKUP and r.target is None and not r.attached and r.leave_s is None
    speed = kin.value_or(r.speed, phys.robot.speed)
    arrive = r.busy_s + max(0.0, dist - phys.robot.pickup_radius) / speed
    fill = dt - since
    just_put = bool(r.bin_log) and r.bin_log[-1][1] + phys.picker.drop_time > w.tick_end - dt + EPS   # 前の箱を置き終えたばかり
    same = heading and not just_put and arrive + since <= dt
    collecting = r.phase is R.AT_PICKUP or (r.phase is R.TO_PICKUP and r.target is not None)   # 相手の前の箱を積む・取りに行く
    if same:
        kind = "same_tick"
    elif heading and not just_put and arrive - fill < phys.picker.drop_time:
        kind = "soon"
    elif collecting and dist <= phys.robot.pickup_radius + EPS:
        kind = "near"
    else:
        kind = "away"
    return {"cid": w.n_dropped, "pid": pid, "t_put": w.tick_end - since, "x": p.pos[0], "y": p.pos[1], "kg": p.crate_kg,
            "last": not agents.more_to_pick(w, pid), "robot_phase": r.phase.name,
            "robot_has_target": r.target is not None, "robot_busy_s": r.busy_s, "robot_bins": r.bin_count,
            "dist_m": dist, "heading": heading, "arrive_s": arrive if heading else "", "fill_s": fill,
            "wait_s": arrive - fill if heading else "", "same_tick": same, "kind": kind}


def watch(drops: list[dict], dt: float):
    """agents.start_drop を、置く直前の状態を drops に控えてから元の関数を呼ぶものに差し替える。元の関数を返す。"""
    orig = agents.start_drop

    def start_drop(w: World, pid: int, phys) -> None:
        drops.append(look(w, pid, phys, dt))
        orig(w, pid, phys)

    agents.start_drop = start_drop
    return orig


def trials(setup) -> list[tuple[str, str, int, int]]:
    """本番の F2 の試行（区画, 仕立て, 積載, 反復）。区画 → 仕立て → 積載 → 反復の順に並べる（f2_drops.csv の並び。
    本番の runs.csv の行の並びとは違う。本番との照合は、並びではなく鍵で引く）。"""
    return [(c.name, tr, k, rep) for c in setup.conditions for tr in setup.trainings
            for k in setup.kappa.levels for rep in range(setup.rt.n_reps)]


def measured_rows(method: str = METHOD) -> dict[tuple[str, str, int, int], dict[str, str]]:
    """本番の runs.csv のうち、その方式（既定は F2）の行。鍵は（区画, 仕立て, 積載, 反復）。"""
    with open(ROOT / "runs.csv", encoding="utf-8") as f:
        return {(r["cond"], r["training"], int(r["kappa"]), int(r["rep"])): r
                for r in csv.DictReader(f) if r["method"] == method}


def same_as_measured(m: dict, row: dict[str, str], what: object) -> None:
    """回し直した指標 m が、本番の runs.csv の行 row と、指標の列の全部で厳密に同じかを確かめる（違えば止まる）。"""
    for col in (f.name for f in fields(Metrics)):
        if col in row and float(row[col]) != float(m[col]):
            raise SystemExit(f"{what} の {col} が本番と違う: 回し直し {m[col]} / 本番 {row[col]}")


def count_one(task: tuple[str, str, int, int]) -> tuple[dict, list[dict]]:
    """F2 の 1 試行を、本番と同じ手順（runner.run_condition と同じ並び）で回し直す。置く直前の状態を控える。"""
    field, training, kappa, rep = task
    setup = load_setup(EXP)
    mode, u = setup.harvest_modes[0], setup.u_levels[0]
    s = tree_setup(grid_setup(setup), mode, setup.robot_speed_levels[0], u, kappa)
    cond = build_conditions(s, load_training_specs(EXP), training)[field]
    seed = s.rt.seed + rep
    policy = get_policy(METHOD)
    w = runner.build_world(cond, s, u=u, seed=seed, harvest_mode=mode, grouped=getattr(policy, "grouped", False))
    clock, erec, drops = Clock(dt=s.rt.dt), CrateEventRecorder(), []
    orig = watch(drops, s.rt.dt)
    try:
        engine.run(w, s, policy, clock, s.rt.max_time, recorder=erec)
    finally:
        agents.start_drop = orig
    erec.finalize(w, clock.t)
    m = asdict(metrics(w, clock, erec.events, breaks=getattr(s, "breaks", None)))
    log = {cid: (t_load, t_depot) for cid, _t_put, t_load, t_depot in w.crate_log}
    keys = {"cond": base_name(field), "training": training, "kappa": kappa, "R": cond.R, "rep": rep, "seed": seed}
    return m, [keys | d | {"t_load": log[d["cid"]][0], "t_depot": log[d["cid"]][1]} for d in drops]


def count() -> None:
    setup, measured = load_setup(EXP), measured_rows()
    tasks = trials(setup)
    assert len(tasks) == len(measured) == 90, (len(tasks), len(measured))
    rows: list[dict] = []
    for (field, training, kappa, rep), (m, drops) in zip(tasks, imap_ordered(count_one, tasks, workers=_sim_workers())):
        key = (base_name(field), training, kappa, rep)
        same_as_measured(m, measured[key], key)
        assert len(drops) == m["n_ground"] == int(measured[key]["n_ground"]), (key, len(drops), m["n_ground"])
        rows += drops
    with open(ROOT / "f2_drops.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=DROP_COLS)
        out.writeheader()
        out.writerows(rows)
    n_last = sum(r["last"] for r in rows)
    logging.info("90 試行とも、指標が本番の runs.csv と一致")
    logging.info("置いた箱 %d（その人の最後の箱 %d・途中の箱 %d）", len(rows), n_last, len(rows) - n_last)
    names = {"same_tick": "ロボットが先に着くのに置いた。0 のはず", "soon": "置く時間より短い待ちで着けるのに置いた。0 のはず",
             "near": "手前 2 m 以内で、前の箱を積み始めたばかり・取りに行く途中", "away": "離れていた"}
    for kind in KINDS:
        logging.info("  %s（%s）: %d 箱", kind, names[kind], sum(r["kind"] == kind for r in rows))
    for kind in sorted({(r["robot_phase"], r["robot_has_target"], r["heading"]) for r in rows}):
        n = sum((r["robot_phase"], r["robot_has_target"], r["heading"]) == kind for r in rows)
        logging.info("  置いた時のロボット: 相 %s・畝の箱へ向かっている %s・戻る途中 %s … %d 箱", *kind, n)
    logging.info("wrote %s", ROOT / "f2_drops.csv")
    n_bad = sum(r["kind"] in ("same_tick", "soon") for r in rows)
    if n_bad:                                              # 配車は、この箱を置かないはず
        raise SystemExit(f"すぐ着くロボットがいるのに置いた箱が {n_bad} 箱ある（配車の誤り）。f2_drops.csv の kind の列を見る")


def scenes(rows: list[dict[str, str]]) -> list[list[str]]:
    """f2_drops.csv の行（並びのまま）から、動画にする場面を、計画書 §2 (v3) の決まりで選ぶ。video・demo の引数を返す。

    普通に置いて積む場面: S1 の最初の 1 箱と、M3 の最初の 1 箱（重なって置いた箱は除く）。窓は、置いた時刻の 120 s 前
      （0 より前なら 0）から、拠点に着いた時刻の 30 s 後まで。16 倍速。
    重なって置いた場面: 重なって置いた箱（same_tick。配車が置かないはずの箱で、あれば誤りを調べるために描く）を、
      並びの順に 3 つまで。窓は、置いた時刻の 20 s 前から、積み始めた時刻の 20 s 後まで。等倍。
    重なって置いた箱が 1 つも無ければ（ふつうは無い）、手で組んだ場面（demo）を 1 つ。
    窓の秒は、始まりを切り下げ、終わりを切り上げて整数にする。区画の名前は <区画>R<台数>。
    """
    def args(r: dict[str, str], label: str, before: float, end: str, after: float, speedup: int) -> list[str]:
        t0 = max(0, math.floor(float(r["t_put"]) - before))
        t1 = math.ceil(float(r[end]) + after)
        return ["video", "--field", f'{r["cond"]}R{r["R"]}', "--training", r["training"], "--kappa", r["kappa"],
                "--rep", r["rep"], "--window", str(t0), str(t1), "--label", label, "--speedup", str(speedup)]

    same = [r for r in rows if r["same_tick"] == "True"]
    out: list[list[str]] = []
    for cond, label in (("S1", "drop_s1"), ("M3", "drop_m3")):
        first = next((r for r in rows if r["cond"] == cond and r["same_tick"] != "True"), None)
        if first is not None:
            out.append(args(first, label, 120.0, "t_depot", 30.0, 16))
    out += [args(r, f"same_tick_{k}", 20.0, "t_load", 20.0, 1) for k, r in enumerate(same[:3], 1)]
    if not same:
        out.append(["demo"])
    return out


def video(field: str, training: str, kappa: int, rep: int, window: tuple[float, float], label: str,
          speedup: float, method: str = METHOD, replace_main: bool = False) -> None:
    """本番の 1 試行（既定は F2）を、記録付きで回し直し（指標が本番と一致することを確かめる）、時間窓を mp4 に描く。

    置き場所は results/cea09_pair/check/<label>/（記録は traces/、mp4 は viz/ の下）。本番の記録と動画には触らない。
    replace_main が真の時だけ、照合と描画が済んだ後に、できた記録と mp4 を、本番の同じ場所（results/cea09_pair/ の
    traces/・viz/ の下の、同じ名前のファイル）へ写して置き換える。置き換えるのは、本番にもうあるファイルだけ。
    """
    setup, report, trainings = load_setup(EXP), load_report(EXP, KappaReportSpec), load_training_specs(EXP)
    mode, u = setup.harvest_modes[0], setup.u_levels[0]
    seed = setup.rt.seed + rep
    one = grid_setup(setup).model_copy(update={"trainings": [training], "methods": [method],
                                                "rt": setup.rt.model_copy(update={"seed": seed})})
    s = tree_setup(one, mode, one.robot_speed_levels[0], u, kappa)
    conds = expand_by_training(one, trainings, one.trainings)
    viz = report.viz.model_copy(update={"full_formats": (), "win_formats": ("mp4",), "win_speedup": speedup})
    vp = kappa_viz.VizPlan(cells=(VizCellSpec(field=field, method=method, u=u, seed=seed, window=window),),
                           viz=viz, kappas=(kappa,), modes=(mode,), root=ROOT / "check" / label)
    cell = (field, training, method)
    plan = kappa_viz.record_plan(vp, mode, u, kappa, s, conds, trainings)
    assert set(plan) == {cell}, set(plan)
    cond = next(c for c in conds if (c.name, c.training.name) == (field, training))
    (row,) = rep_rows(s, [cond], [method], s.rt.dt, s.rt.max_time, u, seed, 1, harvest_mode=mode, record_plan=plan)
    key = (base_name(field), training, kappa, rep)
    same_as_measured(row, measured_rows(method)[key], key)
    logging.info("%s %s: 指標が本番の runs.csv と一致", method, key)
    names = kappa_viz.render(vp, mode, u, kappa, s, trainings)
    made = [recording.bundle_path(kappa_viz.tree_dir(vp.root, "traces", mode, u, kappa), cell)]
    made += [kappa_viz.tree_dir(vp.root, "viz", mode, u, kappa) / field / training / method / name for name in names]
    for path in made:
        logging.info("wrote %s", path)
    if replace_main:
        mains = [ROOT / path.relative_to(vp.root) for path in made]
        missing = [str(m) for m in mains if not m.exists()]
        if missing:                                        # 1 つでも無ければ、どれも置き換えない
            raise SystemExit(f"本番に同じ名前のファイルが無い: {missing}")
        for path, main in zip(made, mains):
            shutil.copy2(path, main)
            logging.info("replaced %s", main)


def demo_world() -> tuple[World, SimpleNamespace]:
    """「ロボットの戻りと満杯が同じ tick に重なる」場面（手で組んだ世界。1 人・1 台・積載 2 箱・x = 2 m の線の上）。

    作業者は (2, 40) で摘んでいて、40.375 s に箱が満杯になる（箱 10 kg・0.125 kg/s・初めに 4.953125 kg）。ロボットは
    拠点から戻る途中で、(2, 17.875) を 0.5 m/s で作業者へ向かう。手前 2 m（(2, 38)）までは 20.125 m で、40.25 s に着く。
    どちらも 81 tick 目（40.0〜40.5 s）の中で、ロボットが着く方が 0.125 s 早い。配車は箱を置かず、40.25 s に着いた
    ロボットの荷台に、40.375 s に箱が載る（作業者は止まらない）。
    """
    p = PickerRT(pos=(2.0, 40.0), seq=(), crate_kg=4.953125, pick_left=25.046875, phase=P.PICKING, rate_kg_s=0.125)
    r = RobotRT(pos=(2.0, 17.875), phase=R.TO_PICKUP, mate=0, ready=False)
    w = World(field=Field(40.0, 60.0), box_kg=10.0, pickers=(p,), robots=(r,), pickup_radius=2.0)
    phys = SimpleNamespace(
        robot=SimpleNamespace(speed=0.5, exchange_time=0.0, unload_time=0.0, unload_time_per_crate=10.0,
                              ground_load_time=10.0, pickup_radius=2.0, overrides={}, bin_capacity=2),
        picker=SimpleNamespace(harvest_rate=36.0, walk_speed_mean=1.0, carry_speed_factor=1.0,
                               self_unload_time=0.0, drop_time=10.0),
        crate=SimpleNamespace(capacity=10.0),
        dispatch=SimpleNamespace(wait_aware_dwell_weight=1.0, full_order="fifo"),
        breaks=SimpleNamespace(enabled=False, work_block=1.0, break_dur=1.0))
    return w, phys


def demo(start: float, end: float, speedup: float) -> None:
    """手で組んだ場面を end 秒まで動かし、start〜end の全部の tick を mp4 に描く（本番の試行ではない。果房は描かれない）。

    既定は 30〜60 s を等倍で描く（61 枚・約 30 秒）。ロボットは 40.5 s のフレームから水色（付いている）になり、
    作業者は緑（摘んでいる）のまま止まらない。箱は置かれないので、三角は出ない。
    """
    from src.analysis import viz_rt                       # matplotlib を引くので、使う時にだけ読む
    w, phys = demo_world()
    clock, policy, rec = Clock(dt=0.5), FollowDrop(), FrameRecorder(stride=1, window=(start, end))
    rec.capture(w, clock.t)
    while clock.t < end:
        engine.step(w, phys, policy, clock.t, clock.dt)
        clock.tick()
        rec.capture(w, clock.t)
    trace = RtTrace(field_W=w.field.W, field_H=w.field.H, depot=w.field.depot, frames=tuple(rec.frames),
                    makespan=clock.t)
    fps = max(1, round(speedup / clock.dt))
    out = viz_rt.save(trace, f"demo: robot returns and the crate fills in the same tick (follow_f2)  {speedup:g}x realtime",
                      ROOT / "check" / "demo" / "same_tick.mp4", fps=fps)
    logging.info("置いた箱 %d・待ち %.3f s・ロボットが付いた %s", w.n_dropped, w.pickers[0].phase_s[P.WAITING],
                 w.robots[0].attached)
    logging.info("wrote %s", out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("count")
    v = sub.add_parser("video")
    v.add_argument("--field", required=True)               # 区画の名前（S1R8・M3R5）
    v.add_argument("--training", required=True)
    v.add_argument("--kappa", type=int, required=True)
    v.add_argument("--rep", type=int, required=True)       # 反復（0〜4。種は rt.seed ＋ 反復）
    v.add_argument("--window", type=float, nargs=2, required=True)   # 描く時間窓 [s]
    v.add_argument("--label", required=True)               # 置き場所 results/cea09_pair/check/<label>/
    v.add_argument("--speedup", type=float, default=16.0)  # 何倍速で描くか（本番の動画と同じ 16 倍が既定）
    v.add_argument("--method", default=METHOD)             # 方式（既定は追従 F2）
    v.add_argument("--replace-main", action="store_true")  # できた記録と mp4 で、本番の同じ名前のファイルを置き換える
    sub.add_parser("scenes")
    d = sub.add_parser("demo")
    d.add_argument("--start", type=float, default=30.0)    # 描き始める時刻 [s]
    d.add_argument("--end", type=float, default=60.0)      # 描き終える時刻 [s]
    d.add_argument("--speedup", type=float, default=1.0)   # 等倍（ロボットが付く前後を見る）
    a = ap.parse_args()
    if a.cmd == "count":
        count()
    elif a.cmd == "scenes":
        with open(ROOT / "f2_drops.csv", encoding="utf-8") as f:
            for cmd in scenes(list(csv.DictReader(f))):
                print("uv run python run_cea09_check.py " + " ".join(cmd))
    elif a.cmd == "video":
        video(a.field, a.training, a.kappa, a.rep, (a.window[0], a.window[1]), a.label, a.speedup,
              method=a.method, replace_main=a.replace_main)
    else:
        demo(a.start, a.end, a.speedup)


if __name__ == "__main__":
    main()
