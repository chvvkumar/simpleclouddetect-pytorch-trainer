from cloudtrainer.jobs.store import RunStore


def test_create_update_and_list(runs_dir):
    store = RunStore(runs_dir)
    run_id = store.create_run(preset="fast", data_dir="/data", class_names=["A", "B"])
    store.append_event(run_id, {"epoch": 1, "val_accuracy": 0.5})
    store.finish_run(run_id, status="succeeded",
                     metrics={"accuracy": 0.9, "confusion": [[1, 0], [0, 1]],
                              "class_names": ["A", "B"], "per_class": {}})
    runs = store.list_runs()
    assert len(runs) == 1
    assert runs[0]["status"] == "succeeded"
    assert runs[0]["accuracy"] == 0.9

    full = store.get_run(run_id)
    assert full["events"] == [{"epoch": 1, "val_accuracy": 0.5}]
    assert full["metrics"]["accuracy"] == 0.9


def test_run_dir_paths(runs_dir):
    store = RunStore(runs_dir)
    run_id = store.create_run(preset="fast", data_dir="/d", class_names=["A", "B"])
    import os
    assert os.path.isdir(store.run_dir(run_id))
