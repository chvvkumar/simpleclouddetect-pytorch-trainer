import os
from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates

from cloudtrainer.config import (
    default_data_dir, raw_data_dir, thinned_dir, presorted_dir, prepared_dir)

_TEMPLATES = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))


def build_pages_router():
    router = APIRouter()

    @router.get("/")
    def overview(request: Request):
        # Landing page: the pipeline overview. Recent runs load via /api/runs in JS.
        return _TEMPLATES.TemplateResponse(request, "overview.html", {})

    @router.get("/train")
    def train_page(request: Request):
        # Default to the final training dataset (/data). Use the Prepare step only
        # if your source images are full-size and need resizing first.
        return _TEMPLATES.TemplateResponse(
            request, "train.html", {"default_data_dir": default_data_dir()})

    @router.get("/runs")
    def runs_page(request: Request):
        # Runs list. Data loads via /api/runs in JS.
        return _TEMPLATES.TemplateResponse(request, "runs.html", {})

    @router.get("/runs/{run_id}")
    def results(request: Request, run_id: str):
        return _TEMPLATES.TemplateResponse(
            request, "results.html", {"run_id": run_id})

    @router.get("/thin")
    def thin_page(request: Request):
        return _TEMPLATES.TemplateResponse(
            request, "thin.html",
            {"default_source": raw_data_dir(), "default_out": thinned_dir()})

    @router.get("/sort")
    def sort_page(request: Request):
        # Sort now defaults to the thinned output, not the full raw set.
        return _TEMPLATES.TemplateResponse(
            request, "sort.html",
            {"default_source": thinned_dir(), "default_out": presorted_dir()})

    @router.get("/prepare")
    def prepare_page(request: Request):
        return _TEMPLATES.TemplateResponse(
            request, "prepare.html",
            {"default_source": default_data_dir(), "default_out": prepared_dir()})

    @router.get("/settings")
    def settings_page(request: Request):
        return _TEMPLATES.TemplateResponse(request, "settings.html", {})

    return router
