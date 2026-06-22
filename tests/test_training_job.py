import pytest
torch = pytest.importorskip("torch")
import os
from cloudtrainer.jobs.store import RunStore
from cloudtrainer.jobs.worker import make_training_run_fn


def test_training_job_produces_model_and_metrics(runs_dir, tiny_dataset):
    data_dir, names = tiny_dataset
    store = RunStore(runs_dir)
    run_id = store.create_run("fast", data_dir, names)
    run_fn = make_training_run_fn(device="cpu", pretrained=False)
    run_fn({"run_id": run_id, "data_dir": data_dir, "preset": "fast",
            "overrides": {"epochs": 1, "batch_size": 8}}, store)

    full = store.get_run(run_id)
    assert full["summary"]["status"] == "succeeded"
    assert full["metrics"]["accuracy"] is not None
    assert os.path.exists(os.path.join(store.run_dir(run_id), "model.onnx"))
    assert os.path.exists(os.path.join(store.run_dir(run_id), "labels.txt"))


def test_stopped_run_after_an_epoch_still_exports_model(runs_dir, tiny_dataset):
    # Stopping a run that has completed at least one epoch keeps the best-so-far
    # weights: the model must be exported (downloadable) and marked cancelled.
    data_dir, names = tiny_dataset
    store = RunStore(runs_dir)
    run_id = store.create_run("fast", data_dir, names)
    run_fn = make_training_run_fn(device="cpu", pretrained=False)

    # should_stop trips only after the first epoch has been recorded.
    epoch_done = {"v": False}
    job = {"run_id": run_id, "data_dir": data_dir, "preset": "fast",
           "overrides": {"epochs": 5, "batch_size": 8},
           "should_stop": lambda: epoch_done["v"]}
    # Wrap on_epoch via the manager hook the worker would set; here we emulate it
    # by flipping the flag once train_model logs its first epoch through the store.
    orig_append = store.append_event
    def append_and_flag(rid, ev):
        orig_append(rid, ev)
        epoch_done["v"] = True
    store.append_event = append_and_flag

    run_fn(job, store)

    full = store.get_run(run_id)
    assert full["summary"]["status"] == "cancelled"
    assert os.path.exists(os.path.join(store.run_dir(run_id), "model.onnx"))
    assert os.path.exists(os.path.join(store.run_dir(run_id), "labels.txt"))
