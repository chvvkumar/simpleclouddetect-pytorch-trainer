import threading
import logging

logger = logging.getLogger("cloudtrainer.jobs")


class ProgressJobManager:
    """Runs background jobs in threads with in-memory progress tracking.

    Each job has an id like '<prefix>-0001'. `submit(fn)` starts
    `fn(progress_cb, should_stop)` in a thread; fn must return a summary dict.
    progress_cb(processed, total, counts) updates live status. should_stop() is a
    callable the work loop should poll so `cancel(jid)` can stop it cooperatively.
    """

    def __init__(self, prefix="job"):
        self.prefix = prefix
        self._lock = threading.Lock()
        self._jobs = {}
        self._cancels = {}  # jid -> threading.Event, kept out of the JSON status
        self._counter = 0

    def submit(self, fn):
        with self._lock:
            self._counter += 1
            jid = f"{self.prefix}-{self._counter:04d}"
            self._jobs[jid] = {
                "status": "running", "processed": 0, "total": 0,
                "counts": {}, "out_dir": None, "error": None, "summary": None,
            }
            cancel = threading.Event()
            self._cancels[jid] = cancel

        def progress(processed, total, counts):
            job = self._jobs[jid]
            job["processed"] = processed
            job["total"] = total
            job["counts"] = dict(counts)

        def run():
            try:
                summary = fn(progress, cancel.is_set)
                job = self._jobs[jid]
                job["summary"] = summary
                job["out_dir"] = summary.get("out_dir")
                job["counts"] = summary.get("counts", job["counts"])
                job["total"] = summary.get("total", job["total"])
                # A job that returned after a stop request is cancelled, not done.
                job["status"] = "cancelled" if cancel.is_set() else "succeeded"
            except Exception as e:
                logger.exception("job %s failed", jid)
                self._jobs[jid]["status"] = "cancelled" if cancel.is_set() else "failed"
                self._jobs[jid]["error"] = str(e)

        threading.Thread(target=run, daemon=True).start()
        return jid

    def cancel(self, jid):
        """Request cooperative cancellation of a job. Returns False if unknown."""
        ev = self._cancels.get(jid)
        if ev is None:
            return False
        ev.set()
        return True

    def status(self, jid):
        return self._jobs.get(jid)


# Backward-compatible alias (sort step used this name).
class SortManager(ProgressJobManager):
    def __init__(self):
        super().__init__(prefix="sort")
