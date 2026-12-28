"""シミュレーションの実行の管理。1 本ごとに子プロセスを作り、同時に回すのは MAX_RUN 本まで。"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import uuid

from . import ROOT
from .text import msg

MAX_RUN, MAX_KEEP = 2, 200


class Job:
    def __init__(self, raw: dict) -> None:
        self.id, self.raw = uuid.uuid4().hex, raw
        self.state, self.share, self.field_h = "waiting", 0.0, 0.0        # waiting・running・done・error・cancelled
        self.why, self.result, self.took_s = None, None, None
        self.proc: subprocess.Popen | None = None

    def view(self) -> dict:
        return {k: getattr(self, k) for k in ("id", "state", "share", "field_h", "why", "result", "took_s")}


class Jobs:
    def __init__(self) -> None:
        self.lock, self.all, self.closed = threading.Lock(), {}, False

    def add(self, raw: dict) -> Job:
        job = Job(raw)
        with self.lock:
            for old in [j for j in self.all.values() if j.state not in ("waiting", "running")][:max(len(self.all) - MAX_KEEP, 0)]:
                del self.all[old.id]
            self.all[job.id] = job
        self._next()
        return job

    def _next(self) -> None:
        """空きがあれば、待っている物を古い順に始める。"""
        with self.lock:
            while not self.closed and sum(j.state == "running" for j in self.all.values()) < MAX_RUN:
                job = next((j for j in self.all.values() if j.state == "waiting"), None)
                if job is None:
                    return
                job.proc = subprocess.Popen([sys.executable, "-m", "app.worker"], cwd=ROOT, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
                job.state = "running"
                threading.Thread(target=self._watch, args=(job,), daemon=True).start()

    def _watch(self, job: Job) -> None:
        end = None
        try:
            job.proc.stdin.write(json.dumps(job.raw))
            job.proc.stdin.close()
            for line in job.proc.stdout:
                x = json.loads(line)
                if x["type"] == "progress":
                    job.share, job.field_h = x["share"], x["field_h"]
                else:
                    end = x
        except (OSError, ValueError):
            pass
        job.proc.wait()
        with self.lock:
            if job.state == "running":
                if end and end["type"] == "done":
                    job.result, job.took_s, job.share, job.state = end["result"], end["took_s"], 1.0, "done"
                else:
                    job.why = end["why"] if end else msg("error.process")
                    job.state = "error"
        self._next()

    def cancel(self, job: Job) -> None:
        with self.lock:
            run = job.state == "running"
            if job.state in ("waiting", "running"):
                job.state = "cancelled"
        if run:
            job.proc.terminate()                          # この画面が始めた、この 1 本だけを止める

    def close(self) -> None:
        with self.lock:
            self.closed = True
            left = [j for j in self.all.values() if j.state in ("waiting", "running")]
        for j in left:
            self.cancel(j)
        for j in left:
            if j.proc:
                try:
                    j.proc.wait(3)
                except subprocess.TimeoutExpired:
                    j.proc.kill()
