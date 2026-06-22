from cloudtrainer.jobs.store import RunStore


def test_reconcile_marks_running_as_failed(runs_dir):
    store = RunStore(runs_dir)
    rid = store.create_run("best", "/data", ["A", "B"])      # left in 'running'
    assert store.list_runs()[0]["status"] == "running"

    reconciled = store.reconcile_interrupted()
    assert reconciled == [rid]
    assert store.list_runs()[0]["status"] == "failed"
    assert "interrupted" in store.get_run(rid)["error"]["error"]


def test_reconcile_leaves_finished_runs_alone(runs_dir):
    store = RunStore(runs_dir)
    rid = store.create_run("fast", "/data", ["A", "B"])
    store.finish_run(rid, status="succeeded",
                     metrics={"accuracy": 1.0, "confusion": [[1, 0], [0, 1]],
                              "class_names": ["A", "B"], "per_class": {}})
    assert store.reconcile_interrupted() == []
    assert store.list_runs()[0]["status"] == "succeeded"


def test_app_startup_reconciles(runs_dir):
    # A run left 'running' before the app starts should be failed after create_app.
    pre = RunStore(runs_dir)
    rid = pre.create_run("best", "/data", ["A", "B"])
    from cloudtrainer.app import create_app
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    assert app.state.store.get_run(rid)["summary"]["status"] == "failed"
