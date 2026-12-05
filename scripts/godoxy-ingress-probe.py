#!/usr/bin/env python3
"""Loopback fixture backend and stdlib HTTP/SSE/TLS probe client."""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import signal
import socket
import ssl
import sys
import threading
import time


try:
    from godoxy_fixture import (
        FixtureHandler as FixtureHandler,
        FixtureServer,
        FixtureState as FixtureState,
    )
    from godoxy_http import (
        ProbeError,
        SocketReader,
        SseParser,
        iter_body,
        parse_expected_header,
        parse_header_option,
        parse_target,
        response_headers,
        MAX_HEADER_BYTES as MAX_HEADER_BYTES,
    )
except ModuleNotFoundError as exc:
    if exc.name not in ["godoxy_fixture", "godoxy_http"]:
        raise
    from scripts.godoxy_fixture import (
        FixtureHandler as FixtureHandler,
        FixtureServer,
        FixtureState as FixtureState,
    )
    from scripts.godoxy_http import (
        ProbeError,
        SocketReader,
        SseParser,
        iter_body,
        parse_expected_header,
        parse_header_option,
        parse_target,
        response_headers,
        MAX_HEADER_BYTES as MAX_HEADER_BYTES,
    )

DEFAULT_MAX_BODY_BYTES = 8 * 1024 * 1024


def require_loopback(bind: str) -> None:
    try:
        address = ipaddress.ip_address(bind)
    except ValueError as exc:
        raise ProbeError(
            "invalid_bind", "fixture bind must be a literal loopback address"
        ) from exc
    if not address.is_loopback:
        raise ProbeError("invalid_bind", "fixture bind must be loopback")


def run_server(args: argparse.Namespace) -> int:
    require_loopback(args.bind)
    if bool(args.tls_cert) != bool(args.tls_key):
        raise ProbeError(
            "invalid_tls_config", "--tls-cert and --tls-key must be supplied together"
        )
    tls_context = None
    if args.tls_cert:
        tls_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls_context.minimum_version = ssl.TLSVersion.TLSv1_2
        tls_context.load_cert_chain(args.tls_cert, args.tls_key)
    server = FixtureServer((args.bind, args.port), tls_context)
    scheme = "https" if tls_context is not None else "http"
    host = f"[{args.bind}]" if ":" in args.bind else args.bind
    ready = {
        "scheme": scheme,
        "bind": args.bind,
        "port": server.server_port,
        "base_url": f"{scheme}://{host}:{server.server_port}",
    }
    print(f"READY {json.dumps(ready, separators=(',', ':'))}", flush=True)

    def stop(_signum: int, _frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()
    return 0


def make_tls_context(ca_file: str | None) -> ssl.SSLContext:
    try:
        context = ssl.create_default_context(cafile=ca_file)
    except (OSError, ssl.SSLError) as exc:
        raise ProbeError(
            "tls_configuration_error", "unable to load the explicit CA file"
        ) from exc
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def read_sse_response(args, reader, headers, header_received_at, response):
    content_type = headers.get("content-type", "").lower()
    if "text/event-stream" not in content_type:
        raise ProbeError(
            "assertion_failed", "response is not text/event-stream", response
        )
    parser = SseParser()
    events: list[dict] = []
    event_receive_times: list[float] = []
    eof_observed = False
    eof_at: float | None = None
    cancelled_after_events: int | None = None
    for chunk in iter_body(reader, headers, args.read_timeout):
        for event in parser.feed(chunk):
            receive_time = time.time()
            event["received_at"] = receive_time
            event["elapsed_ms"] = round((receive_time - header_received_at) * 1000, 3)
            events.append(event)
            event_receive_times.append(receive_time)
            if args.cancel_after_events and len(events) >= args.cancel_after_events:
                cancelled_after_events = len(events)
                break
        if cancelled_after_events is not None:
            break
    else:
        eof_observed = True
        eof_at = time.time()
    if args.expect_events is not None and len(events) != args.expect_events:
        raise ProbeError(
            "assertion_failed",
            f"expected {args.expect_events} SSE events, got {len(events)}",
            {**response, "events": events, "eof_observed": eof_observed},
        )
    if args.cancel_after_events and cancelled_after_events is None:
        raise ProbeError(
            "assertion_failed",
            "SSE stream ended before cancellation threshold",
            {**response, "events": events, "eof_observed": eof_observed},
        )
    events_before_eof = (
        eof_observed
        and eof_at is not None
        and all(received < eof_at for received in event_receive_times)
    )
    if eof_observed and not events_before_eof:
        raise ProbeError(
            "assertion_failed",
            "SSE event was not observed before EOF",
            {
                **response,
                "events": events,
                "eof_observed": eof_observed,
                "eof_at": eof_at,
            },
        )
    response.update(
        {
            "events": events,
            "eof_observed": eof_observed,
            "eof_at": eof_at,
            "events_before_eof": events_before_eof if eof_observed else None,
            "cancelled_after_events": cancelled_after_events,
        }
    )


def read_body_response(args, reader, headers, response):
    body = bytearray()
    eof_at = None
    for chunk in iter_body(reader, headers, args.read_timeout):
        body.extend(chunk)
        if len(body) > args.max_body_bytes:
            raise ProbeError(
                "body_too_large",
                "response body exceeds the probe limit",
                response,
            )
    eof_at = time.time()
    body_text = bytes(body).decode("utf-8", errors="replace")
    response.update(
        {
            "body": body_text,
            "body_bytes": len(body),
            "eof_observed": True,
            "eof_at": eof_at,
        }
    )
    if args.expect_body_contains and args.expect_body_contains not in body_text:
        raise ProbeError(
            "assertion_failed",
            "expected response body text was not found",
            response,
        )


def run_request(args: argparse.Namespace) -> dict:
    scheme, port, hostname, path, default_host_header = parse_target(args.url)
    if args.ca_file and scheme != "https":
        raise ProbeError("invalid_tls_config", "--ca-file is only valid for https URLs")
    if args.server_name and scheme != "https":
        raise ProbeError(
            "invalid_tls_config", "--server-name is only valid for https URLs"
        )
    if args.header_timeout <= 0 or args.read_timeout <= 0 or args.connect_timeout <= 0:
        raise ProbeError("invalid_timeout", "timeouts must be positive")

    host_header = args.host_header or default_host_header
    if "\r" in host_header or "\n" in host_header or not host_header:
        raise ProbeError("invalid_header", "--host-header is invalid")
    extra_headers = [parse_header_option(value) for value in args.header]
    sock: socket.socket | ssl.SSLSocket | None = None
    response: dict | None = None
    try:
        try:
            sock = socket.create_connection(
                (hostname, port), timeout=args.connect_timeout
            )
        except (OSError, socket.timeout) as exc:
            raise ProbeError("connect_error", "unable to connect to target") from exc
        if scheme == "https":
            context = make_tls_context(args.ca_file)
            server_name = args.server_name or hostname
            try:
                sock = context.wrap_socket(sock, server_hostname=server_name)
            except (ssl.SSLError, OSError) as exc:
                raise ProbeError(
                    "tls_verification_error",
                    "TLS certificate or hostname verification failed",
                ) from exc
        request_headers = [
            f"GET {path} HTTP/1.1",
            f"Host: {host_header}",
            "User-Agent: godoxy-ingress-probe/1",
            f"Accept: {'text/event-stream' if args.sse else '*/*'}",
            "Connection: close",
        ]
        request_headers.extend(f"{name}: {value}" for name, value in extra_headers)
        request = ("\r\n".join(request_headers) + "\r\n\r\n").encode("latin-1")
        sock.settimeout(args.connect_timeout)
        try:
            sock.sendall(request)
        except (OSError, socket.timeout) as exc:
            raise ProbeError("write_error", "unable to send request") from exc

        reader = SocketReader(sock)
        try:
            header_block = reader.read_until(
                b"\r\n\r\n", time.monotonic() + args.header_timeout, "header_timeout"
            )
        except ProbeError as exc:
            raise exc
        header_received_at = time.time()
        status, reason, headers = response_headers(header_block)
        response = {
            "status": status,
            "reason": reason,
            "headers": headers,
            "header_received_at": header_received_at,
        }
        if args.expect_status is not None and status != args.expect_status:
            raise ProbeError(
                "assertion_failed",
                f"expected HTTP status {args.expect_status}, got {status}",
                response,
            )
        for expected in args.expect_header:
            name, expected_value = parse_expected_header(expected)
            if headers.get(name) != expected_value:
                raise ProbeError(
                    "assertion_failed", f"expected response header {name}", response
                )

        if args.sse:
            read_sse_response(args, reader, headers, header_received_at, response)
        else:
            read_body_response(args, reader, headers, response)
        return response
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError as exc:
                logging.warning("probe: failed to close socket: %s", exc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="run the loopback synthetic backend")
    serve.add_argument("--bind", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--tls-cert")
    serve.add_argument("--tls-key")

    request = subparsers.add_parser("request", help="probe one HTTP or HTTPS response")
    request.add_argument("url")
    request.add_argument("--header-timeout", type=float, default=60.0)
    request.add_argument("--connect-timeout", type=float, default=10.0)
    request.add_argument("--read-timeout", type=float, default=30.0)
    request.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    request.add_argument("--ca-file")
    request.add_argument("--server-name")
    request.add_argument("--host-header")
    request.add_argument("--header", action="append", default=[])
    request.add_argument("--expect-status", type=int)
    request.add_argument("--expect-header", action="append", default=[])
    request.add_argument("--expect-body-contains")
    request.add_argument("--sse", action="store_true")
    request.add_argument("--expect-events", type=int)
    request.add_argument("--cancel-after-events", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            if args.port < 0 or args.port > 65535:
                raise ProbeError("invalid_port", "port must be between 0 and 65535")
            return run_server(args)
        if args.expect_events is not None and args.expect_events < 1:
            raise ProbeError("invalid_expectation", "--expect-events must be positive")
        if args.cancel_after_events is not None and args.cancel_after_events < 1:
            raise ProbeError(
                "invalid_expectation", "--cancel-after-events must be positive"
            )
        response = run_request(args)
        print(json.dumps({"ok": True, "response": response}, separators=(",", ":")))
        return 0
    except ProbeError as exc:
        payload = {"ok": False, "error": {"type": exc.error_type, "message": str(exc)}}
        if exc.response is not None:
            payload["response"] = exc.response
        print(json.dumps(payload, separators=(",", ":")))
        return 1
    except (OSError, ValueError, ssl.SSLError) as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": {"type": "configuration_error", "message": str(exc)},
                },
                separators=(",", ":"),
            )
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
