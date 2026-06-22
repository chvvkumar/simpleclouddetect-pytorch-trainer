import time
from cloudtrainer.jobs.store import RunStore
from cloudtrainer.jobs.worker import JobManager


def fake_run_fn(job, store):
    store.append_event(job["run_id"], {"epoch": 1, "val_accuracy": 1.0})
    store.finish_run(job["run_id"], status="succeeded",
                     metrics={"accuracy": 1.0, "confusion": [[1]], "class_names": ["A"], "per_class": {}})


def test_worker_processes_job(runs_dir):
    store = RunStore(runs_dir)
    mgr = JobManager(store, run_fn=fake_run_fn)
    run_id = store.create_run("fast", "/data", ["A", "B"])
    mgr.submit({"run_id": run_id, "data_dir": "/data", "preset": "fast", "overrides": {}})
    for _ in range(50):
        if store.list_runs()[0]["status"] == "succeeded":
            break
        time.sleep(0.05)
    assert store.list_runs()[0]["status"] == "succeeded"
    mgr.shutdown()


def test_worker_marks_failure_on_exception(runs_dir):
    store = RunStore(runs_dir)

    def boom(job, store):
        raise RuntimeError("kaboom")

    mgr = JobManager(store, run_fn=boom)
    run_id = store.create_run("fast", "/data", ["A", "B"])
    mgr.submit({"run_id": run_id, "data_dir": "/data", "preset": "fast", "overrides": {}})
    for _ in range(50):
        if store.list_runs()[0]["status"] in ("failed", "succeeded"):
            break
        time.sleep(0.05)
    assert store.list_runs()[0]["status"] == "failed"
    assert store.get_run(run_id)["error"]["error"].startswith("kaboom") or "kaboom" in store.get_run(run_id)["error"]["error"]
    mgr.shutdown()
