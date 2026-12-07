import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class FakeOllama:
    """A tiny local server that speaks Ollama's API. `reply_fn(messages) -> text` scripts the model."""

    def __init__(self, reply_fn):
        outer = self
        self.requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._send({"models": [{"name": "fake:latest"}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(req)
                self._send({"message": {"role": "assistant", "content": reply_fn(req["messages"])}, "done": True})

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.host = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ScriptedBrain:
    """A brain that returns pre-written outputs in order (no server needed)."""

    def __init__(self, outputs):
        self.outputs, self.seen = list(outputs), []

    def respond(self, history, memories):
        self.seen.append(list(history))
        return self.outputs.pop(0)


def fake_get_factory(pages):
    """pages: {substring-of-url: (bytes, content_type)}. Returns a `get(url)` for the Web class."""
    calls = []

    def get(url):
        calls.append(url)
        for key, value in pages.items():
            if key in url:
                return value
        raise ConnectionError(f"no fake page for {url}")
    get.calls = calls
    return get
