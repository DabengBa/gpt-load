#!/usr/bin/env python3
"""Isolated Litestream last-commit restore proof for U002.

Runs only in a temporary Docker bind mount with a distinct project/container
name. No production path or existing volume is touched.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex

import sqlite3
import subprocess


import time
import uuid


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rehearsal", HERE / "local-rehearsal.py")
rehearsal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rehearsal)


def write_key(path):
    path.write_text("u002-" + uuid.uuid4().hex, encoding="ascii")
    os.chmod(path, 0o600)


def command(args, **kwargs):
    return subprocess.run(args, check=True, text=True, capture_output=True, **kwargs)


def sync_point(litestream, socket, db):
    for _ in range(100):
        result = json.loads(
            command(
                [
                    litestream,
                    "sync",
                    "-socket",
                    str(socket),
                    "-wait",
                    "-timeout",
                    "10",
                    "-json",
                    str(db),
                ]
            ).stdout
        )
        replica_txid = result.get("replica_txid")
        if replica_txid is not None and replica_txid >= result["txid"] > 0:
            return result
        time.sleep(0.1)
    raise RuntimeError("sync did not produce a covered TXID")


def force_checkpoint(db):
    with sqlite3.connect(db) as connection:
        busy_timeout = connection.execute("PRAGMA busy_timeout").fetchone()[0]
        connection.execute("PRAGMA busy_timeout=5000")
        try:
            result = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        finally:
            connection.execute(f"PRAGMA busy_timeout={busy_timeout}")
    if not result or result[0] != 0:
        print("checkpoint_busy", json.dumps(result), flush=True)
    return {"checkpoint": result, "busy_timeout": busy_timeout}


def wait_health(name):
    deadline = time.monotonic() + 120
    while True:
        try:
            health = json.loads(
                rehearsal.command(
                    [
                        "docker",
                        "exec",
                        name,
                        "wget",
                        "-qO-",
                        "-T",
                        "5",
                        "http://127.0.0.1:3001/health",
                    ],
                    timeout=10,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                ).stdout
            )
            if health.get("status") == "ok":
                return health
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError("isolated app health timeout")
        time.sleep(1)


def seed_group(name, channel="openai", credential="u002-smoke-credential"):
    payload = json.dumps(
        {"channel_id": channel, "models": [], "credential": credential}
    )
    script = (
        'wget -qO- -T 10 --header="Authorization: Bearer $(cat /app/data/auth.key)" '
        '--header="Content-Type: application/json" '
        f'--header="Idempotency-Key: {uuid.uuid4()}" --post-data='
        + shlex.quote(payload)
        + " http://127.0.0.1:3001/api/groups"
    )
    result = subprocess.run(
        ["docker", "exec", name, "sh", "-c", script],
        timeout=20,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"group seed failed: {result.stderr.decode(errors='replace')}"
        )
    data = rehearsal.envelope(json.loads(result.stdout))
    if not data.get("group_id") or not data.get("credential_id"):
        raise RuntimeError("could not seed a group through the app API")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--litestream", required=True, help="Litestream v0.5.18 binary")
    parser.add_argument("--image", required=True, help="locally built gpt-load image")
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="existing absolute temporary root, owned by the operator",
    )
    parser.add_argument("--container", default="u002-litestream-smoke")
    args = parser.parse_args()

    root = rehearsal.check_root(args.root)
    litestream = Path(args.litestream).resolve()
    version = command([litestream, "version"]).stdout.strip()
    if "v0.5.18" not in version and not version.startswith("(development build"):
        raise RuntimeError(f"unexpected Litestream version: {version}")
    print("litestream_version", version)

    work = root / "data"
    db = work / "gpt-load.db"
    replica = root / "replica"
    socket = root / "litestream.sock"
    config = root / "litestream.yml"
    work.mkdir()
    replica.mkdir()
    write_key(work / "auth.key")
    write_key(work / "encryption.key")
    config.write_text(
        f"socket:\n  enabled: true\n  path: {socket}\n  permissions: 0600\n"
        f"dbs:\n  - path: {db}\n    replicas:\n      - type: file\n        path: {replica}\n"
    )

    keys_env = rehearsal.make_env_file(work)
    start_args = rehearsal.docker_start_args(args.image, work, args.container, keys_env)
    start_args[2:2] = ["--user", f"{os.getuid()}:{os.getgid()}"]
    rehearsal.command(start_args, timeout=120, stdout=subprocess.DEVNULL)
    try:
        health = wait_health(args.container)
        print("app_health", json.dumps(health, sort_keys=True))
        print("seed_group", json.dumps(seed_group(args.container), sort_keys=True))
        env = os.environ.copy()
        env["LITESTREAM_SOCKET"] = str(socket)
        process = subprocess.Popen(
            [litestream, "replicate", "-config", config],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        try:
            deadline = time.monotonic() + 20
            while not socket.exists() and time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(process.stdout.read())
                time.sleep(0.1)
            if not socket.exists():
                raise RuntimeError("Litestream control socket timeout")

            rehearsal.stop_container(args.container)
            print("checkpoint_1", json.dumps(force_checkpoint(db)))
            first = sync_point(litestream, socket, db)
            txid_hex = format(first["txid"], "016x")
            print("saved_restore_point", json.dumps(first), txid_hex)

            start_args = rehearsal.docker_start_args(
                args.image, work, args.container, keys_env
            )
            start_args[2:2] = ["--user", f"{os.getuid()}:{os.getgid()}"]
            rehearsal.command(start_args, timeout=120, stdout=subprocess.DEVNULL)
            health = wait_health(args.container)
            print("second_start_health", json.dumps(health, sort_keys=True))
            seed_group2 = seed_group(
                args.container, "anthropic", "u002-smoke-second-start"
            )
            print("second_start_seed", json.dumps(seed_group2, sort_keys=True))
            rehearsal.stop_container(args.container)
            print("checkpoint_2", json.dumps(force_checkpoint(db)))
            final = sync_point(litestream, socket, db)
            print("final_sync", json.dumps(final))
            if final["txid"] <= first["txid"]:
                raise RuntimeError("second start did not create a later committed TXID")

            plan = json.loads(
                command(
                    [
                        litestream,
                        "restore",
                        "-config",
                        config,
                        "-txid",
                        txid_hex,
                        "-dry-run",
                        "-json",
                        db,
                    ]
                ).stdout
            )
            print("restore_plan", json.dumps(plan))
            if plan["max_txid"] != txid_hex:
                raise RuntimeError("saved TXID is outside the restore plan")

            restored = root / "restored.db"
            output = command(
                [
                    litestream,
                    "restore",
                    "-config",
                    config,
                    "-txid",
                    txid_hex,
                    "-o",
                    restored,
                    "-force",
                    "-integrity-check",
                    "quick",
                    "-json",
                    db,
                ]
            ).stdout
            result = json.loads(output[output.find("{") :])
            print("restore_result", json.dumps(result))
            if result["txid"] != txid_hex or result["integrity_check"] != "quick":
                raise RuntimeError("restore did not land on the saved TXID")

            with sqlite3.connect(restored) as connection:
                integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
                groups = connection.execute(
                    "SELECT count(*) FROM sqlite_master WHERE type='table'"
                ).fetchone()[0]
            print("restored_db", json.dumps({"integrity": integrity, "tables": groups}))
            if integrity != "ok" or groups <= 0:
                raise RuntimeError("restored database failed integrity check")
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    finally:
        rehearsal.stop_container(args.container)
        keys_env.unlink(missing_ok=True)
        print("smoke_complete")


if __name__ == "__main__":
    main()
