from __future__ import annotations

import json
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


class FixtureState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cases: dict[str, dict] = {}

    def begin_stream(self, case: str) -> None:
        with self._lock:
            self._cases[case] = {
                "case": case,
                "started_at": time.time(),
                "headers_sent_at": None,
                "events_sent": 0,
                "event_log": [],
                "disconnect_observed": False,
                "disconnect_reason": None,
                "active": True,
                "finished_at": None,
            }

    def _case(self, case: str) -> dict:
        return self._cases.setdefault(
            case,
            {
                "case": case,
                "started_at": time.time(),
                "headers_sent_at": None,
                "events_sent": 0,
                "event_log": [],
                "disconnect_observed": False,
                "disconnect_reason": None,
                "active": True,
                "finished_at": None,
            },
        )

    def headers_sent(self, case: str) -> None:
        with self._lock:
            self._case(case)["headers_sent_at"] = time.time()

    def event_sent(self, case: str, index: int) -> None:
        with self._lock:
            current = self._case(case)
            current["events_sent"] = index
            current["event_log"].append({"index": index, "sent_at": time.time()})

    def disconnect(self, case: str, reason: str) -> None:
        with self._lock:
            current = self._case(case)
            current["disconnect_observed"] = True
            current["disconnect_reason"] = reason
            current["active"] = False
            current["finished_at"] = time.time()

    def finish(self, case: str) -> None:
        with self._lock:
            current = self._case(case)
            current["active"] = False
            current["finished_at"] = time.time()

    def snapshot(self, case: str) -> dict | None:
        with self._lock:
            current = self._cases.get(case)
            return None if current is None else json.loads(json.dumps(current))


class FixtureHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    routes = {
        "/delay-headers": "_delay_headers",
        "/sse": "_sse",
        "/status": "_status",
        "/json-error": "_json_error",
        "/health": "_health",
    }

    @property
    def state(self) -> FixtureState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, _format: str, *_args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802 - required by BaseHTTPRequestHandler
        parsed = urlsplit(self.path)
        query = parse_qs(parsed.query, keep_blank_values=True)
        route = self.routes.get(parsed.path)
        try:
            if route is None:
                self._send_text(404, "not found")
            else:
                getattr(self, route)(query)
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError):
            self.close_connection = True

    def _health(self, _query: dict[str, list[str]]) -> None:
        self._send_json(200, {"status": "ok"})

    def _value(self, query: dict[str, list[str]], name: str, default: str) -> str:
        value = query.get(name, [default])[0]
        if "\r" in value or "\n" in value:
            raise ValueError(f"invalid {name}")
        return value

    def _float_value(
        self, query: dict[str, list[str]], name: str, default: float, maximum: float
    ) -> float:
        value = float(self._value(query, name, str(default)))
        if value < 0 or value > maximum:
            raise ValueError(f"{name} must be between 0 and {maximum}")
        return value

    def _int_value(
        self,
        query: dict[str, list[str]],
        name: str,
        default: int,
        minimum: int,
        maximum: int,
    ) -> int:
        value = int(self._value(query, name, str(default)))
        if value < minimum or value > maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}")
        return value

    def _delay_headers(self, query: dict[str, list[str]]) -> None:
        delay = self._float_value(query, "delay", 0, 3600)
        case = self._value(query, "case", "delay")
        time.sleep(delay)
        self._send_text(200, "delayed", {"X-Fixture-Case": case})

    def _sse(self, query: dict[str, list[str]]) -> None:
        case = self._value(query, "case", "sse")
        event_count = self._int_value(query, "events", 3, 1, 100)
        interval = self._float_value(query, "interval", 0.25, 60)
        self.state.begin_stream(case)
        disconnected = False
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Fixture-Case", case)
            self.end_headers()
            self.wfile.flush()
            self.state.headers_sent(case)
            for index in range(1, event_count + 1):
                if index > 1:
                    time.sleep(interval)
                payload = (
                    f'id: {index}\nevent: fixture\ndata: {{"event": {index}}}\n\n'
                ).encode("utf-8")
                self.wfile.write(payload)
                self.wfile.flush()
                self.state.event_sent(case, index)
        except (BrokenPipeError, ConnectionResetError, ssl.SSLError, OSError) as exc:
            disconnected = True
            self.state.disconnect(case, type(exc).__name__)
        finally:
            if not disconnected:
                self.state.finish(case)

    def _status(self, query: dict[str, list[str]]) -> None:
        case = self._value(query, "case", "")
        if not case:
            self._send_json(400, {"error": "case is required"})
            return
        snapshot = self.state.snapshot(case)
        if snapshot is None:
            self._send_json(404, {"error": "unknown case", "case": case})
            return
        self._send_json(200, snapshot)

    def _json_error(self, query: dict[str, list[str]]) -> None:
        status = self._int_value(query, "status", 429, 400, 599)
        case = self._value(query, "case", "json-error")
        body = {"error": "synthetic", "case": case}
        self._send_json(
            status, body, {"X-Fixture-Error": "synthetic", "X-Fixture-Case": case}
        )

    def _send_text(
        self, status: int, body: str, extra_headers: dict[str, str] | None = None
    ) -> None:
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(encoded)
        self.wfile.flush()
        self.close_connection = True

    def _send_json(
        self, status: int, body: dict, extra_headers: dict[str, str] | None = None
    ) -> None:
        encoded = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(encoded)
        self.wfile.flush()
        self.close_connection = True


class FixtureServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self, address: tuple[str, int], tls_context: ssl.SSLContext | None
    ) -> None:
        super().__init__(address, FixtureHandler)
        self.state = FixtureState()
        if tls_context is not None:
            self.socket = tls_context.wrap_socket(self.socket, server_side=True)
