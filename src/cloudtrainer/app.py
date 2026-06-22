import logging
import os
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from cloudtrainer.jobs.store import RunStore
from cloudtrainer.jobs.worker import JobManager, make_training_run_fn
from cloudtrainer.jobs.sortman import ProgressJobManager
from cloudtrainer.api.routes import build_router
from cloudtrainer.config import runs_root as default_runs_root
from cloudtrainer.device import device_log_line, pick_device
from cloudtrainer.ui.pages import build_pages_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def create_app(runs_root=None, run_fn=None):
    root = runs_root or default_runs_root()
    store = RunStore(root)
    interrupted = store.reconcile_interrupted()
    if interrupted:
        logging.getLogger("cloudtrainer").info(
            "marked %d interrupted run(s) as failed: %s", len(interrupted), interrupted)
    if run_fn is None:
        kind, _ = pick_device()
        run_fn = make_training_run_fn(device=kind, pretrained=True)
    manager = JobManager(store, run_fn=run_fn)
    thin_manager = ProgressJobManager(prefix="thin")
    sort_manager = ProgressJobManager(prefix="sort")
    prepare_manager = ProgressJobManager(prefix="prep")

    app = FastAPI(title="cloudtrainer")
    app.include_router(build_router(store, manager, sort_manager, prepare_manager,
                                    thin_manager))
    app.include_router(build_pages_router())
    static_dir = os.path.join(os.path.dirname(__file__), "ui", "static")
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.on_event("startup")
    def _log_device():
        logging.getLogger("cloudtrainer").info(device_log_line())

    app.state.store = store
    app.state.manager = manager
    app.state.thin_manager = thin_manager
    app.state.sort_manager = sort_manager
    app.state.prepare_manager = prepare_manager
    return app
