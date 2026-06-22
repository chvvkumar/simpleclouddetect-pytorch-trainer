import json
import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

from cloudtrainer.app import create_app
from cloudtrainer.jobs.store import RunStore
from cloudtrainer.jobs.worker import JobManager
from cloudtrainer.jobs.sortman import ProgressJobManager
from cloudtrainer.prepare import prepare_dataset


# ---- ProgressJobManager cooperative cancel (used by sort + prepare) ----

def test_progress_manager_cancels_running_job():
    mgr = ProgressJobManager(prefix="job")
    started = threading.Event()

    def fn(progress, should_stop):
        started.set()
        n = 0
        while not should_stop():
            n += 1
            progress(n, 1000, {})
            time.sleep(0.005)
        return {"total": n, "out_dir": None, "counts": {}}

    jid = mgr.submit(fn)
    assert started.wait(2)
    assert mgr.cancel(jid) is True
    for _ in range(200):
        if mgr.status(jid)["status"] != "running":
            break
        time.sleep(0.02)
    assert mgr.status(jid)["status"] == "cancelled"


def test_progress_manager_cancel_unknown_returns_false():
    mgr = ProgressJobManager(prefix="job")
    assert mgr.cancel("job-9999") is False


def test_progress_manager_status_stays_json_serializable():
    # The cancel plumbing must not leak a threading.Event into the status dict.
    mgr = ProgressJobManager(prefix="job")
    done = threading.Event()

    def fn(progress, should_stop):
        done.set()
        return {"total": 0, "out_dir": None, "counts": {}}

    jid = mgr.submit(fn)
    assert done.wait(2)
    for _ in range(100):
        if mgr.status(jid)["status"] != "running":
            break
        time.sleep(0.02)
    json.dumps(mgr.status(jid))  # raises if a non-serializable object slipped in


# ---- prepare_dataset honours should_stop ----

def test_prepare_dataset_stops_before_doing_work(tiny_dataset, tmp_path):
    src, names = tiny_dataset
    out = os.path.join(tmp_path, "prepared")
    summary = prepare_dataset(src, out, should_stop=lambda: True)
    # Asked to stop immediately, so no image is written.
    assert sum(summary["counts"][c] for c in names) == 0


# ---- JobManager (training) cooperative cancel via job["should_stop"] ----

def _looping_run_fn(job, store):
    should_stop = job.get("should_stop") or (lambda: False)
    started = job.get("_started")
    if started:
        started.set()
    while not should_stop():
        time.sleep(0.005)
    store.finish_run(job["run_id"], status="cancelled", error="stopped by user")


def test_jobmanager_cancel_signals_running_job(runs_dir):
    store = RunStore(runs_dir)
    started = threading.Event()
    mgr = JobManager(store, run_fn=_looping_run_fn)
    run_id = store.create_run("fast", "/data", ["A", "B"])
    mgr.submit({"run_id": run_id, "data_dir": "/data", "preset": "fast",
                "overrides": {}, "_started": started})
    assert started.wait(2)
    assert mgr.cancel(run_id) is True
    for _ in range(200):
        if store.list_runs()[0]["status"] != "running":
            break
        time.sleep(0.02)
    assert store.list_runs()[0]["status"] == "cancelled"
    mgr.shutdown()


def test_jobmanager_cancel_wrong_run_returns_false(runs_dir):
    store = RunStore(runs_dir)
    mgr = JobManager(store, run_fn=lambda job, store: None)
    assert mgr.cancel("run-9999") is False
    mgr.shutdown()


# ---- API stop endpoints ----

def test_job_stop_endpoint(runs_dir):
    started = threading.Event()
    app = create_app(runs_root=runs_dir, run_fn=_looping_run_fn)
    c = TestClient(app)
    store = app.state.store
    mgr = app.state.manager
    run_id = store.create_run("fast", "/data", ["A", "B"])
    mgr.submit({"run_id": run_id, "data_dir": "/data", "preset": "fast",
                "overrides": {}, "_started": started})
    assert started.wait(2)
    r = c.post(f"/api/jobs/{run_id}/stop")
    assert r.status_code == 200
    for _ in range(200):
        if c.get(f"/api/jobs/{run_id}").json()["status"] != "running":
            break
        time.sleep(0.02)
    assert c.get(f"/api/jobs/{run_id}").json()["status"] == "cancelled"


def test_job_stop_unknown_returns_404(runs_dir):
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    r = c.post("/api/jobs/run-9999/stop")
    assert r.status_code == 404


def test_job_stop_when_not_the_current_run_returns_409(runs_dir):
    # A run that exists in the store but is not the job currently training
    # cannot be cancelled here.
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    run_id = app.state.store.create_run("fast", "/data", ["A", "B"])
    r = c.post(f"/api/jobs/{run_id}/stop")
    assert r.status_code == 409


def test_job_status_exposes_progress_key(runs_dir):
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    run_id = app.state.store.create_run("fast", "/data", ["A", "B"])
    body = c.get(f"/api/jobs/{run_id}").json()
    assert "progress" in body  # present even when idle (None)


def test_prepare_stop_unknown_returns_404(runs_dir):
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    r = c.post("/api/prepare/prep-9999/stop")
    assert r.status_code == 404


def test_sort_stop_unknown_returns_404(runs_dir):
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    r = c.post("/api/sort/sort-9999/stop")
    assert r.status_code == 404
