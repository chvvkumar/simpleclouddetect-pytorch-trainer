import socket

import httpx
import uvicorn
from fastapi import FastAPI

from cloudtrainer import desktop


def test_find_free_port_is_bindable():
    port = desktop.find_free_port()
    assert isinstance(port, int)
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
    finally:
        s.close()


def test_make_server_returns_uvicorn_server():
    app = FastAPI()
    server = desktop.make_server(app, port=0)
    assert isinstance(server, uvicorn.Server)
    assert server.config.host == "127.0.0.1"


def test_wait_for_health_ok(monkeypatch):
    class FakeResp:
        status_code = 200

        def json(self):
            return {"status": "ok"}

    monkeypatch.setattr(httpx, "get", lambda *a, **k: FakeResp())
    assert desktop.wait_for_health("http://127.0.0.1:9999", timeout=1.0) is True


def test_wait_for_health_timeout(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("nope")

    monkeypatch.setattr(httpx, "get", boom)
    assert desktop.wait_for_health("http://127.0.0.1:9999", timeout=0.3) is False


def test_serve_in_thread_starts_and_should_exit_shuts_down():
    app = FastAPI()

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    port = desktop.find_free_port()
    server = desktop.make_server(app, port=port)
    thread = desktop.serve_in_thread(server)
    try:
        assert thread.is_alive()
        assert desktop.wait_for_health(f"http://127.0.0.1:{port}", timeout=10.0) is True
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
    assert not thread.is_alive()
