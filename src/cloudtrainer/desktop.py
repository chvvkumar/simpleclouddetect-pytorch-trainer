"""Desktop entry point: in-process uvicorn server + pywebview window.

The pywebview (`webview`) import is performed lazily inside ``Api`` methods and
``main`` so this module imports cleanly without pywebview installed, which keeps
it testable and Docker-safe. uvicorn and httpx are already dependencies, so they
are imported at module top.
"""
import socket
import threading
import time

import httpx
import uvicorn

from cloudtrainer.app import create_app


def find_free_port() -> int:
    """Return an ephemeral port assigned by the OS on 127.0.0.1."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def make_server(app, host: str = "127.0.0.1", port: int = 0) -> uvicorn.Server:
    """Build a configured uvicorn.Server. Does not start it."""
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    return uvicorn.Server(config)


def serve_in_thread(server: uvicorn.Server) -> threading.Thread:
    """Run ``server.run()`` in a started daemon thread and return the thread."""
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return thread


def wait_for_health(base_url: str, timeout: float = 30.0) -> bool:
    """Poll ``{base_url}/api/health`` until it returns ok, or timeout elapses."""
    url = base_url.rstrip("/") + "/api/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(url, timeout=1.0)
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(0.1)
    return False


class Api:
    """pywebview JS bridge exposed to the window."""

    def pick_folder(self):
        """Open the native folder dialog; return the chosen path or None."""
        import webview

        result = webview.windows[0].create_file_dialog(webview.FOLDER_DIALOG)
        if not result:
            return None
        return result[0]


def main() -> None:
    app = create_app()
    port = find_free_port()
    server = make_server(app, port=port)
    serve_in_thread(server)

    base_url = f"http://127.0.0.1:{port}"
    wait_for_health(base_url)

    import webview

    webview.create_window("Cloud Detect Trainer", base_url, js_api=Api())
    try:
        webview.start()
    finally:
        server.should_exit = True


if __name__ == "__main__":
    main()
