from __future__ import annotations

from collections import OrderedDict
import socket
import ssl
import time
from urllib.parse import urlsplit

MAX_HEADER_BYTES = 64 * 1024


class ProbeError(Exception):
    def __init__(
        self, error_type: str, message: str, response: dict | None = None
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.response = response


class SocketReader:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.buffer = bytearray()

    def _receive(
        self, deadline: float, error_type: str, allow_eof: bool = False
    ) -> bool:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProbeError(error_type, "read deadline exceeded")
            self.sock.settimeout(min(remaining, 1.0))
            try:
                data = self.sock.recv(65536)
            except socket.timeout as exc:
                if time.monotonic() >= deadline:
                    raise ProbeError(error_type, "read deadline exceeded") from exc
                continue
            except ssl.SSLWantReadError:
                continue
            except ssl.SSLError as exc:
                raise ProbeError("tls_read_error", "TLS read failed") from exc
            except OSError as exc:
                raise ProbeError("read_error", "socket read failed") from exc
            if not data:
                if allow_eof:
                    return False
                raise ProbeError(
                    "connection_closed",
                    "connection closed before response was complete",
                )
            self.buffer.extend(data)
            return True

    def read_until(self, delimiter: bytes, deadline: float, error_type: str) -> bytes:
        while True:
            index = self.buffer.find(delimiter)
            if index >= 0:
                end = index + len(delimiter)
                result = bytes(self.buffer[:end])
                del self.buffer[:end]
                return result
            if len(self.buffer) > MAX_HEADER_BYTES:
                raise ProbeError(
                    "header_too_large", "response headers exceed the probe limit"
                )
            self._receive(deadline, error_type)

    def read_exact(self, size: int, deadline: float, error_type: str) -> bytes:
        while len(self.buffer) < size:
            self._receive(deadline, error_type)
        result = bytes(self.buffer[:size])
        del self.buffer[:size]
        return result

    def read_some(self, deadline: float, error_type: str) -> bytes:
        if self.buffer:
            result = bytes(self.buffer)
            self.buffer.clear()
            return result
        if not self._receive(deadline, error_type, allow_eof=True):
            return b""
        result = bytes(self.buffer)
        self.buffer.clear()
        return result


class SseParser:
    def __init__(self) -> None:
        self._buffer = ""
        self._event: OrderedDict[str, list[str]] = OrderedDict()

    def feed(self, chunk: bytes) -> list[dict]:
        self._buffer += chunk.decode("utf-8", errors="replace")
        events: list[dict] = []
        while True:
            separator = self._buffer.find("\n")
            if separator < 0:
                break
            line = self._buffer[:separator]
            self._buffer = self._buffer[separator + 1 :]
            if line.endswith("\r"):
                line = line[:-1]
            if line == "":
                event = self._finish_event()
                if event is not None:
                    events.append(event)
                continue
            if line.startswith(":"):
                continue
            field, separator, value = line.partition(":")
            if not separator:
                value = ""
            elif value.startswith(" "):
                value = value[1:]
            self._event.setdefault(field, []).append(value)
        return events

    def _finish_event(self) -> dict | None:
        if not self._event:
            return None
        event = {
            "event": self._event.get("event", ["message"])[-1],
            "data": "\n".join(self._event.get("data", [])),
        }
        if "id" in self._event:
            event["id"] = self._event["id"][-1]
        self._event.clear()
        return event


def parse_target(url: str) -> tuple[str, int, str, str, str]:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise ProbeError("invalid_url", "URL scheme must be http or https")
    if parsed.username is not None or parsed.password is not None:
        raise ProbeError("invalid_url", "URL credentials are not accepted")
    if parsed.fragment:
        raise ProbeError("invalid_url", "URL fragments are not sent to the server")
    if parsed.hostname is None:
        raise ProbeError("invalid_url", "URL hostname is required")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ProbeError("invalid_url", "URL port is invalid") from exc
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    host = parsed.hostname
    host_header = f"[{host}]" if ":" in host else host
    if parsed.port is not None:
        host_header += f":{parsed.port}"
    return parsed.scheme, port, host, path, host_header


def parse_header_option(value: str) -> tuple[str, str]:
    name, separator, header_value = value.partition(":")
    if not separator or not name.strip() or "\r" in value or "\n" in value:
        raise ProbeError("invalid_header", "--header must be NAME:VALUE")
    return name.strip(), header_value.strip()


def parse_expected_header(value: str) -> tuple[str, str]:
    name, separator, expected = value.partition("=")
    if not separator or not name.strip():
        raise ProbeError("invalid_expectation", "--expect-header must be NAME=VALUE")
    return name.strip().lower(), expected


def response_headers(block: bytes) -> tuple[int, str, dict[str, str]]:
    lines = block[:-4].split(b"\r\n")
    if not lines or not lines[0].startswith(b"HTTP/"):
        raise ProbeError("invalid_response", "invalid HTTP status line")
    status_parts = lines[0].decode("latin-1").split(" ", 2)
    if len(status_parts) < 2:
        raise ProbeError("invalid_response", "invalid HTTP status line")
    try:
        status = int(status_parts[1])
    except ValueError as exc:
        raise ProbeError("invalid_response", "invalid HTTP status code") from exc
    reason = status_parts[2] if len(status_parts) == 3 else ""
    headers: dict[str, list[str]] = {}
    for line in lines[1:]:
        if not line:
            continue
        try:
            raw_name, raw_value = line.split(b":", 1)
        except ValueError as exc:
            raise ProbeError(
                "invalid_response", "invalid HTTP response header"
            ) from exc
        name = raw_name.decode("latin-1").strip().lower()
        value = raw_value.decode("latin-1").strip()
        headers.setdefault(name, []).append(value)
    collapsed: dict[str, str] = {}
    for name, values in headers.items():
        collapsed[name] = ", ".join(values)
    return status, reason, collapsed


def iter_body(reader: SocketReader, headers: dict[str, str], read_timeout: float):
    body_deadline = time.monotonic() + read_timeout
    transfer_encoding = headers.get("transfer-encoding", "").lower()
    if "chunked" in transfer_encoding:
        while True:
            line = reader.read_until(b"\r\n", body_deadline, "read_timeout")[:-2]
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError as exc:
                raise ProbeError("invalid_body", "invalid chunk size") from exc
            if size == 0:
                while True:
                    trailer = reader.read_until(b"\r\n", body_deadline, "read_timeout")
                    if trailer == b"\r\n":
                        return
            chunk = reader.read_exact(size, body_deadline, "read_timeout")
            terminator = reader.read_exact(2, body_deadline, "read_timeout")
            if terminator != b"\r\n":
                raise ProbeError("invalid_body", "invalid chunk terminator")
            yield chunk
        return

    if "content-length" in headers:
        try:
            remaining = int(headers["content-length"])
        except ValueError as exc:
            raise ProbeError("invalid_body", "invalid Content-Length") from exc
        if remaining < 0:
            raise ProbeError("invalid_body", "negative Content-Length")
        while remaining:
            chunk = reader.read_exact(
                min(65536, remaining), body_deadline, "read_timeout"
            )
            remaining -= len(chunk)
            yield chunk
        return

    while True:
        chunk = reader.read_some(body_deadline, "read_timeout")
        if not chunk:
            return
        yield chunk
