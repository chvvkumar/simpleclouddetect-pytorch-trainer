import io
from fastapi import APIRouter, HTTPException, UploadFile, File, Request
from PIL import Image

from cloudtrainer.schemas import (
    ScanRequest, JobRequest, PredictUrlRequest, SortRequest, PrepareRequest,
    ThinRequest, SettingsRequest)
from cloudtrainer.dataset import scan_dataset
from cloudtrainer.device import pick_device
from cloudtrainer import settings as settings_mod

# (settings key -> workspace subdir) for the generalized path layout.
_PATH_KEYS = [
    ("raw", "RawData"),
    ("thinned", "ThinnedData"),
    ("sorted", "SortedData"),
    ("data", "CuratedData"),
    ("prepared", "PreparedData"),
    ("runs", "TrainerRuns"),
]


def _resolved_paths() -> dict:
    return {key: settings_mod.resolve_path(key, subdir)
            for key, subdir in _PATH_KEYS}


def build_router(store, manager, sort_manager=None, prepare_manager=None,
                 thin_manager=None):
    router = APIRouter(prefix="/api")

    @router.get("/health")
    def health():
        return {"status": "ok"}

    @router.get("/device")
    def device():
        kind, name = pick_device()
        return {"device": kind, "name": name}

    @router.get("/settings")
    def get_settings():
        data = settings_mod.load_settings()
        return {"workspace_root": settings_mod.workspace_root(),
                "paths": data.get("paths") or {},
                "resolved": _resolved_paths()}

    @router.post("/settings")
    def update_settings(req: SettingsRequest):
        import os
        paths = {k: v for k, v in (req.paths or {}).items() if v}
        data = {"workspace_root": req.workspace_root or "", "paths": paths}
        settings_mod.save_settings(data)
        resolved = _resolved_paths()
        for p in resolved.values():
            os.makedirs(p, exist_ok=True)
        return {"workspace_root": settings_mod.workspace_root(),
                "paths": paths, "resolved": resolved}

    @router.post("/scan")
    def scan(req: ScanRequest):
        try:
            res = scan_dataset(req.data_dir)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return {"class_names": res.class_names, "counts": res.counts,
                "total": res.total, "warnings": res.warnings}

    @router.post("/jobs")
    def create_job(req: JobRequest):
        try:
            res = scan_dataset(req.data_dir)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        run_id = store.create_run(req.preset, req.data_dir, res.class_names)
        manager.submit({"run_id": run_id, "data_dir": req.data_dir,
                        "preset": req.preset, "overrides": req.overrides})
        return {"job_id": run_id}

    @router.post("/jobs/{run_id}/stop")
    def stop_job(run_id: str):
        if not store.get_run(run_id):
            raise HTTPException(status_code=404, detail="run not found")
        if not manager.cancel(run_id):
            raise HTTPException(status_code=409, detail="run is not currently training")
        return {"status": "stopping"}

    @router.get("/jobs/{run_id}")
    def job_status(run_id: str):
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="run not found")
        events = run["events"]
        return {"status": run["summary"]["status"],
                "latest": events[-1] if events else None,
                "events": events,
                "progress": manager.progress(run_id),
                "error": run["error"]}

    @router.get("/runs")
    def list_runs():
        return store.list_runs()

    @router.get("/runs/{run_id}")
    def get_run(run_id: str):
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="run not found")
        return run

    def _predictor(run_id):
        import os
        run = store.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="run not found")
        model_path = os.path.join(store.run_dir(run_id), "model.onnx")
        if not os.path.exists(model_path):
            raise HTTPException(status_code=409, detail="model not ready")
        from cloudtrainer.predict import Predictor
        return Predictor(model_path, run["config"]["class_names"])

    @router.post("/runs/{run_id}/predict")
    def predict_url(run_id: str, req: PredictUrlRequest):
        pred = _predictor(run_id)
        try:
            img = pred.load_image_from_url(req.image_url)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"could not load image: {e}")
        return pred.predict_image(img)

    @router.post("/runs/{run_id}/predict-upload")
    async def predict_upload(run_id: str, file: UploadFile = File(...)):
        pred = _predictor(run_id)
        try:
            data = await file.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"bad image: {e}")
        return pred.predict_image(img)

    @router.get("/runs/{run_id}/model")
    def download_model(run_id: str):
        import os, zipfile, tempfile
        from fastapi.responses import FileResponse
        d = store.run_dir(run_id)
        if not os.path.exists(os.path.join(d, "model.onnx")):
            raise HTTPException(status_code=409, detail="model not ready")
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        with zipfile.ZipFile(tmp.name, "w") as z:
            for name in ("model.onnx", "labels.txt", "metrics.json"):
                p = os.path.join(d, name)
                if os.path.exists(p):
                    z.write(p, arcname=name)
        return FileResponse(tmp.name, filename=f"{run_id}-model.zip", media_type="application/zip")

    @router.post("/thin")
    def start_thin(req: ThinRequest):
        import os
        if thin_manager is None:
            raise HTTPException(status_code=500, detail="thin manager not configured")
        if not os.path.isdir(req.source_dir):
            raise HTTPException(status_code=400, detail=f"source folder not found: {req.source_dir}")
        out_dir = req.out_dir or os.path.join(
            store.root, "thinned", os.path.basename(os.path.normpath(req.source_dir)))

        from cloudtrainer.thin import thin_dataset

        def fn(progress, should_stop):
            return thin_dataset(
                req.source_dir, out_dir,
                min_interval_sec=req.min_interval_sec, hash_threshold=req.hash_threshold,
                progress_cb=lambda p, t, c: progress(p, t, c),
                should_stop=should_stop)

        jid = thin_manager.submit(fn)
        return {"thin_job_id": jid, "out_dir": out_dir}

    @router.get("/thin/{thin_id}")
    def thin_status(thin_id: str):
        st = thin_manager.status(thin_id) if thin_manager else None
        if not st:
            raise HTTPException(status_code=404, detail="thin job not found")
        return st

    @router.post("/thin/{thin_id}/stop")
    def stop_thin(thin_id: str):
        if not thin_manager or not thin_manager.cancel(thin_id):
            raise HTTPException(status_code=404, detail="thin job not found")
        return {"status": "stopping"}

    @router.post("/sort")
    def start_sort(req: SortRequest):
        import os
        if sort_manager is None:
            raise HTTPException(status_code=500, detail="sort manager not configured")
        run = store.get_run(req.run_id)
        if not run:
            raise HTTPException(status_code=404, detail="run not found")
        model_path = os.path.join(store.run_dir(req.run_id), "model.onnx")
        if not os.path.exists(model_path):
            raise HTTPException(status_code=409, detail="model not ready")
        if not os.path.isdir(req.source_dir):
            raise HTTPException(status_code=400, detail=f"source folder not found: {req.source_dir}")
        class_names = run["config"]["class_names"]
        out_dir = req.out_dir or os.path.join(
            store.root, "sorted",
            f"{req.run_id}_{os.path.basename(os.path.normpath(req.source_dir))}")

        from cloudtrainer.sort import classify_and_copy

        def fn(progress, should_stop):
            return classify_and_copy(
                model_path, class_names, req.source_dir, out_dir,
                threshold=req.threshold, move=req.move,
                skip_review=req.skip_review,
                progress_cb=lambda p, t, c: progress(p, t, c),
                should_stop=should_stop)

        sid = sort_manager.submit(fn)
        return {"sort_job_id": sid, "out_dir": out_dir}

    @router.get("/sort/{sort_id}")
    def sort_status(sort_id: str):
        st = sort_manager.status(sort_id) if sort_manager else None
        if not st:
            raise HTTPException(status_code=404, detail="sort job not found")
        return st

    @router.post("/sort/{sort_id}/stop")
    def stop_sort(sort_id: str):
        if not sort_manager or not sort_manager.cancel(sort_id):
            raise HTTPException(status_code=404, detail="sort job not found")
        return {"status": "stopping"}

    @router.post("/prepare")
    def start_prepare(req: PrepareRequest):
        import os
        if prepare_manager is None:
            raise HTTPException(status_code=500, detail="prepare manager not configured")
        if not os.path.isdir(req.source_dir):
            raise HTTPException(status_code=400, detail=f"source folder not found: {req.source_dir}")
        out_dir = req.out_dir or os.path.join(
            store.root, "prepared", os.path.basename(os.path.normpath(req.source_dir)))

        from cloudtrainer.prepare import prepare_dataset

        def fn(progress, should_stop):
            try:
                return prepare_dataset(req.source_dir, out_dir,
                                       progress_cb=lambda p, t, c: progress(p, t, c),
                                       should_stop=should_stop)
            except ValueError as e:
                raise RuntimeError(str(e))

        jid = prepare_manager.submit(fn)
        return {"prepare_job_id": jid, "out_dir": out_dir}

    @router.get("/prepare/{prepare_id}")
    def prepare_status(prepare_id: str):
        st = prepare_manager.status(prepare_id) if prepare_manager else None
        if not st:
            raise HTTPException(status_code=404, detail="prepare job not found")
        return st

    @router.post("/prepare/{prepare_id}/stop")
    def stop_prepare(prepare_id: str):
        if not prepare_manager or not prepare_manager.cancel(prepare_id):
            raise HTTPException(status_code=404, detail="prepare job not found")
        return {"status": "stopping"}

    return router
