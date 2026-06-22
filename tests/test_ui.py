from fastapi.testclient import TestClient
from cloudtrainer.app import create_app


def test_index_page_renders(runs_dir):
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    r = c.get("/")
    assert r.status_code == 200
    assert "Train" in r.text
    assert "data folder" in r.text.lower()


def test_static_served(runs_dir):
    app = create_app(runs_root=runs_dir, run_fn=lambda job, store: None)
    c = TestClient(app)
    assert c.get("/static/app.js").status_code == 200
