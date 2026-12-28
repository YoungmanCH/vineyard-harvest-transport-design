"""操作画面: シミュレーションが芯と同じ値を返す事と、サーバーの動き。小さい区画（40 × 25 m）だけを回す。"""
import dataclasses
import http.client
import json
import threading
import time

import pytest

from app import spec as S, worker
from app.server import Server
import pick6 as P
import run_final_a as A
from src.sim_rt import runner
from src.sim_rt.policy import get_policy

FREE = [dict(way=w, crate="kg10" if w == "self2" else "kg20") for w in S.WAYS if w != "remote"]        # remote は hand と同じ動き
JAM = [dict(way="hand", body="w060"), dict(way="mech", body="w060"), dict(way="hand", body="big", kappa=5)]


@pytest.mark.parametrize("kw", FREE + JAM, ids=lambda k: "-".join(map(str, k.values())))
def test_same_as_core(kw):
    s = S.parse(dict(W=40, H=25, training="vsp", spacing=2.5, N=4, R=2) | kw)
    seen = []
    got = worker.simulate(s, seen.append)
    f, d, v = S.farm(s), S.design(s), S.var(s)
    phys = A.physics(d.way, d.crate, f.rate, v)
    m, _ = runner.run_condition_world(A.condition(f, d, v), phys, get_policy(A.method(d, v)), phys.rt.dt, phys.rt.max_time,
                                      u=v.u, seed=A.seed_of(f, v), harvest_mode="adjacent")
    assert json.dumps(got["metrics"], sort_keys=True) == json.dumps(dataclasses.asdict(m), sort_keys=True)      # 全部の指標
    assert got["hours"] == m.makespan_s / 3600
    share = [x["share"] for x in seen]
    assert share and share == sorted(share) and share[-1] <= 1


@pytest.mark.parametrize("n,u,rep", [(4, 0.10, 0), (4, 0.20, 0), (5, 0.05, 3), (9, 0.20, 1)])
def test_drawn_speeds_match_the_simulation(n, u, rep):
    """割り戻しに使う速さの引きが、シミュレーションの世界の作業者の速さと同じ。"""
    s = S.parse(dict(W=40, H=25, N=n, R=1, u=u, rep=rep))
    f, d, v = S.farm(s), S.design(s), S.var(s)
    phys, seed = A.physics(d.way, d.crate, f.rate, v), A.seed_of(f, v)
    rates = [p.rate_kg_s for p in runner.build_world(A.condition(f, d, v), phys, u=v.u, seed=seed, harvest_mode="adjacent").pickers]
    flat = [p.rate_kg_s for p in runner.build_world(A.condition(f, d, v), phys, u=0.0, seed=seed, harvest_mode="adjacent").pickers]
    mean, low = P.speeds(f, rep, n, u)
    assert sum(rates) / n / flat[0] == pytest.approx(mean, rel=1e-12)
    assert min(rates) / flat[0] == pytest.approx(low, rel=1e-12)


def test_fair_hours_with_other_spread():
    s = S.parse(dict(W=40, H=25, way="self1", N=4, u=0.2))
    got = worker.simulate(s)
    assert got["fair_hours"] == pytest.approx(got["hours"] * P.speeds(S.farm(s), 0, 4, 0.2)[0])
    assert got["fair_hours"] != got["hours"] and got["dwell_h"] is None
    nine = worker.simulate(s.model_copy(update={"N": 9}))
    assert nine["fair_hours"] == nine["hours"]


# ===== サーバー =====
@pytest.fixture
def server():
    x = Server(0)
    threading.Thread(target=x.serve_forever, daemon=True).start()
    yield x
    x.shutdown()
    x.jobs.close()
    x.server_close()


def ask(server, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
    c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"} | (headers or {}))
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, json.loads(data) if r.headers.get_content_type() == "application/json" else data


def wait(server, job, ok, limit=90):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        _, x = ask(server, "GET", f"/api/sim/{job}")
        if ok(x):
            return x
        time.sleep(0.1)
    raise AssertionError(f"終わらない: {x}")


def test_local_only_and_foreign_sites_refused(server):
    assert server.server_address[0] == "127.0.0.1"
    assert ask(server, "GET", "/api/meta")[0] == 200
    assert ask(server, "GET", "/api/meta", headers={"Host": "evil.example"})[0] == 403
    assert ask(server, "POST", "/api/model", {}, {"Origin": "http://evil.example"})[0] == 403
    assert ask(server, "POST", "/api/model", {}, {"Content-Type": "text/plain"})[0] == 400
    assert ask(server, "GET", "/../pyproject.toml")[0] == 404


def test_errors_keep_the_server_alive(server):
    assert ask(server, "POST", "/api/model", {"W": -3})[0] == 422
    assert ask(server, "POST", "/api/sim", {"way": "hand", "N": 1, "R": 5})[0] == 422
    assert ask(server, "POST", "/api/sim/none/cancel", {})[0] == 404
    assert ask(server, "POST", "/api/yaml/import", {"text": "a: ["})[0] == 422
    assert ask(server, "POST", "/api/model", {})[1]["hours"] > 0


def test_run_queue_and_cancel(server):
    big = dict(W=200, H=100, way="hand", N=10, R=5)
    a, b, c = (ask(server, "POST", "/api/sim", big)[1]["id"] for _ in range(3))
    wait(server, a, lambda x: x["state"] == "running" and x["share"] > 0)
    assert ask(server, "GET", f"/api/sim/{c}")[1]["state"] == "waiting"          # 同時に回すのは 2 本まで
    procs = [server.jobs.all[x].proc for x in (a, b)]
    for x in (c, a, b):
        assert ask(server, "POST", f"/api/sim/{x}/cancel", {})[1]["state"] == "cancelled"
    for p in procs:
        assert p.wait(10) is not None
    small = ask(server, "POST", "/api/sim", dict(W=40, H=25, way="self1", N=4))[1]["id"]
    done = wait(server, small, lambda x: x["state"] not in ("waiting", "running"))
    assert done["state"] == "done" and done["result"]["hours"] > 0
