import queue
import threading
import traceback
import logging

logger = logging.getLogger("cloudtrainer.worker")


class JobManager:
    """Single background thread; one job at a time, the rest queue."""

    def __init__(self, store, run_fn):
        self.store = store
        self.run_fn = run_fn
        self.q = queue.Queue()
        self.current = None
        self._stop = threading.Event()
        self._cancel = threading.Event()  # cancels the job currently running
        self._progress = {}  # run_id -> transient intra-epoch progress (not persisted)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, job):
        self.q.put(job)

    def status(self):
        return {"current": self.current, "queued": self.q.qsize()}

    def progress(self, run_id):
        """Live intra-epoch progress for the running job, or None. Held in memory
        only (per-batch updates are far too frequent to persist to disk)."""
        return self._progress.get(run_id)

    def cancel(self, run_id):
        """Request the running job to stop. Returns False unless run_id is the
        job currently executing (queued/finished runs are not cancellable here)."""
        if self.current == run_id:
            self._cancel.set()
            return True
        return False

    def _loop(self):
        while not self._stop.is_set():
            try:
                job = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            run_id = job["run_id"]
            self.current = run_id
            self._cancel.clear()
            # Passed via the job so the run_fn(job, store) signature stays stable
            # for tests/callers: should_stop for cooperative cancel, on_step for
            # live intra-epoch progress.
            job["should_stop"] = self._cancel.is_set
            job["on_step"] = lambda info, rid=run_id: self._progress.__setitem__(rid, info)
            try:
                self.run_fn(job, self.store)
            except Exception as e:  # never let the worker thread die silently
                logger.exception("job %s failed", run_id)
                self.store.finish_run(run_id, status="failed",
                                      error=f"{e}\n{traceback.format_exc()}")
            finally:
                self.current = None
                self._progress.pop(run_id, None)
                self.q.task_done()

    def shutdown(self):
        self._stop.set()
        self._thread.join(timeout=2)


def make_training_run_fn(device="cpu", pretrained=True):
    import json as _json

    def run_fn(job, store):
        from cloudtrainer.config import resolve_params
        from cloudtrainer.dataset import scan_dataset, stratified_split
        from cloudtrainer.trainer import train_model
        from cloudtrainer.export import export_run
        from cloudtrainer.evaluate import compute_metrics

        run_id = job["run_id"]
        should_stop = job.get("should_stop") or (lambda: False)
        params = resolve_params(job["preset"], job.get("overrides"))
        scan = scan_dataset(job["data_dir"])
        split = stratified_split(scan, val_split=params["val_split"])

        def on_epoch(ev):
            store.append_event(run_id, ev)
            logger.info("EPOCH %s", _json.dumps({"run_id": run_id, **ev}))

        result = train_model(split, params, device=device, on_epoch=on_epoch,
                             pretrained=pretrained, should_stop=should_stop,
                             on_step=job.get("on_step"))
        if result.cancelled and not result.history:
            # Stopped before finishing the first epoch: no usable weights yet.
            store.finish_run(run_id, status="cancelled", error="stopped before first epoch")
            return

        # Final metrics on the validation set from the best model. This also runs
        # for a stopped run (train_model keeps the best weights), so stopping a
        # converged run still yields a downloadable best-so-far model.
        import torch
        from cloudtrainer.dataset import ImageItemsDataset, build_transforms
        from torch.utils.data import DataLoader
        val_ds = ImageItemsDataset(split.val_items, build_transforms(False))
        dl = DataLoader(val_ds, batch_size=params["batch_size"])
        result.model.to(device).eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in dl:
                logits = result.model(x.to(device))
                y_pred.extend(logits.argmax(1).cpu().tolist())
                y_true.extend(y.tolist())
        metrics = compute_metrics(y_true, y_pred, result.class_names) if y_true else {"accuracy": result.best_val_accuracy}
        metrics["history"] = result.history

        export_run(result.model, result.class_names, store.run_dir(run_id),
                   device=device, metadata={"preset": job["preset"], "params": params})
        store.finish_run(run_id, status="cancelled" if result.cancelled else "succeeded",
                         metrics=metrics,
                         error="stopped by user" if result.cancelled else None)

    return run_fn
