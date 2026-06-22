import os
import json
import sqlite3
import threading


class RunStore:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.db_path = os.path.join(root, "runs.db")
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as c:
            c.execute("""CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, created INTEGER, preset TEXT, data_dir TEXT,
                status TEXT, accuracy REAL, num_classes INTEGER)""")

    def _next_id(self):
        with sqlite3.connect(self.db_path) as c:
            n = c.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        return f"run-{n + 1:04d}"

    def run_dir(self, run_id):
        d = os.path.join(self.root, run_id)
        os.makedirs(d, exist_ok=True)
        return d

    def _write_json(self, run_id, name, obj):
        with open(os.path.join(self.run_dir(run_id), name), "w") as f:
            json.dump(obj, f, indent=2)

    def _read_json(self, run_id, name, default=None):
        path = os.path.join(self.run_dir(run_id), name)
        if not os.path.exists(path):
            return default
        with open(path) as f:
            return json.load(f)

    def create_run(self, preset, data_dir, class_names):
        with self._lock:
            run_id = self._next_id()
            with sqlite3.connect(self.db_path) as c:
                c.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                          (run_id, _now(), preset, data_dir, "running", None, len(class_names)))
            self._write_json(run_id, "config.json",
                             {"preset": preset, "data_dir": data_dir, "class_names": class_names})
            self._write_json(run_id, "events.json", [])
        return run_id

    def append_event(self, run_id, event):
        with self._lock:
            events = self._read_json(run_id, "events.json", [])
            events.append(event)
            self._write_json(run_id, "events.json", events)

    def finish_run(self, run_id, status, metrics=None, error=None):
        with self._lock:
            acc = metrics.get("accuracy") if metrics else None
            with sqlite3.connect(self.db_path) as c:
                c.execute("UPDATE runs SET status=?, accuracy=? WHERE id=?", (status, acc, run_id))
            if metrics is not None:
                self._write_json(run_id, "metrics.json", metrics)
            if error is not None:
                self._write_json(run_id, "error.json", {"error": error})

    def list_runs(self):
        with sqlite3.connect(self.db_path) as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT * FROM runs ORDER BY created DESC").fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id):
        rows = {r["id"]: r for r in self.list_runs()}
        if run_id not in rows:
            return None
        return {
            "summary": rows[run_id],
            "config": self._read_json(run_id, "config.json", {}),
            "events": self._read_json(run_id, "events.json", []),
            "metrics": self._read_json(run_id, "metrics.json", None),
            "error": self._read_json(run_id, "error.json", None),
        }

    def reconcile_interrupted(self):
        """Mark any run still 'running' as failed. A fresh process has an empty
        job queue, so a leftover 'running' row is an orphan from a crash or
        restart. Returns the list of reconciled run ids."""
        with self._lock:
            with sqlite3.connect(self.db_path) as c:
                ids = [r[0] for r in c.execute(
                    "SELECT id FROM runs WHERE status='running'").fetchall()]
                c.execute("UPDATE runs SET status='failed' WHERE status='running'")
            for run_id in ids:
                self._write_json(run_id, "error.json",
                                 {"error": "interrupted (process restarted)"})
        return ids


def _now():
    # Avoids Date.now-style nondeterminism concerns; real wall clock is fine here.
    import time
    return int(time.time())
