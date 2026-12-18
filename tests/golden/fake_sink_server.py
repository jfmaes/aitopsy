"""In-process ``aitopsy.sink.http.v1`` server on ``127.0.0.1:0`` with fault injection."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass(slots=True)
class FakeRemote:
    """Remote document store state shared with the request handler."""

    fail_puts: int = 0  # answer the next N PUTs with HTTP 503 and store nothing
    lose_acks: int = 0  # store the next N PUTs but answer 503 (write landed, ACK lost)
    docs: dict[str, dict[str, Any]] = field(default_factory=dict)
    requests: list[tuple[str, str, bytes]] = field(default_factory=list)
    put_count: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def raw_traffic(self) -> str:
        with self.lock:
            return "\n".join(body.decode("utf-8", errors="replace") for _, _, body in self.requests)


def _handler(remote: FakeRemote) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep pytest output clean
            return

        def _key(self) -> str | None:
            parts = self.path.split("?", 1)[0].strip("/").split("/")
            return parts[-1] if len(parts) == 2 and parts[0] == "documents" else None

        def _send(self, status: int, body: Any = None) -> None:
            data = b"" if body is None else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _record(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            with remote.lock:
                remote.requests.append((self.command, self.path, body))
            return body

        def do_PUT(self) -> None:
            body, key = self._record(), self._key()
            if key is None:
                return self._send(404, {"error": "unknown route"})
            with remote.lock:
                remote.put_count += 1
                failing = remote.fail_puts > 0 or remote.lose_acks > 0
                if remote.fail_puts > 0:
                    remote.fail_puts -= 1
                else:
                    remote.lose_acks = max(0, remote.lose_acks - 1)
                    envelope = json.loads(body)
                    remote.docs[key] = {
                        "remote_id": f"remote-{key[:12]}",
                        "content_hash": envelope["content_hash"],
                        "document": envelope["document"],
                    }
            if failing:
                return self._send(503, {"error": "temporarily unavailable"})
            return self._send(200, {"remote_id": f"remote-{key[:12]}",
                                    "content_hash": remote.docs[key]["content_hash"]})

        def do_GET(self) -> None:
            self._record()
            key = self._key()
            with remote.lock:
                doc = remote.docs.get(key or "")
            if doc is None:
                return self._send(404, {"error": "not found"})
            return self._send(200, {"remote_id": doc["remote_id"],
                                    "content_hash": doc["content_hash"]})

        def do_DELETE(self) -> None:
            self._record()
            with remote.lock:
                gone = remote.docs.pop(self._key() or "", None)
            return self._send(200 if gone else 404, {"deleted": gone is not None})

    return Handler


class FakeSinkServer:
    """Context manager serving :class:`FakeRemote` until exit."""

    def __init__(self, remote: FakeRemote | None = None) -> None:
        self.remote = remote or FakeRemote()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self.remote))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> FakeSinkServer:
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class _EmbedHandler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        return

    def _go(self) -> None:
        server: Any = self.server
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        server.hits.append((self.command, self.path, body))
        if self.path.startswith("/hop"):  # an open redirect towards another origin
            self.send_response(302)
            self.send_header("Location", "http://127.0.0.1:9/landing")
            self.end_headers()
            return
        data = json.dumps({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = _go


class FakeEmbedServer(FakeSinkServer):
    """OpenAI-shaped ``/embeddings`` endpoint that records every request it receives."""

    def __init__(self) -> None:
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _EmbedHandler)
        self.httpd.hits = []  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def hits(self) -> list[tuple[str, str, bytes]]:
        return self.httpd.hits  # type: ignore[attr-defined]
