#!/usr/bin/env python3
"""Create an online SQLite snapshot of the running gpt-load database."""

import datetime as dt
import fcntl
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

USAGE = "usage: online-backup.py [--deploy-check]"
STATE_FILES = ("auth.key", "encryption.key")
OPTIONAL_STATE_FILES = ("runtime-state.checkpoint.json",)
LOCK_NAME = ".sqlite-backup.lock"
BACKUP_PARENT = "online-backups"
CURRENT_NAME = "CURRENT"
MAX_AGE_SECONDS = 24 * 60 * 60


class BackupError(Exception):
    pass


def utc_now():
    return dt.datetime.now(dt.UTC)


def parse_timestamp(value):
    try:
        parsed = dt.datetime.fromisoformat(value)
    except (AttributeError, ValueError) as error:
        raise BackupError(f"invalid manifest timestamp: {value}") from error
    if parsed.tzinfo is None:
        raise BackupError(f"manifest timestamp is not UTC: {value}")
    return parsed


def inspect_container():
    try:
        result = subprocess.run(
            ["docker", "inspect", "gpt-load"],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise BackupError(f"docker inspect gpt-load failed: {error}") from error
    if result.returncode != 0:
        raise BackupError(f"docker inspect gpt-load failed: {result.stderr.strip()}")
    try:
        inspection = json.loads(result.stdout)[0]
    except (IndexError, KeyError, TypeError, ValueError) as error:
        raise BackupError("docker inspect gpt-load returned unexpected JSON") from error
    if not inspection.get("State", {}).get("Running"):
        raise BackupError("gpt-load container is not running")
    mounts = [
        mount
        for mount in inspection.get("Mounts", [])
        if mount.get("Destination") == "/app/data"
    ]
    if len(mounts) != 1 or not mounts[0].get("Source"):
        raise BackupError("gpt-load has no unique /app/data volume mount")
    data_dir = Path(mounts[0]["Source"]).resolve()
    environment = {}
    for item in inspection.get("Config", {}).get("Env", []):
        if "=" in item:
            key, value = item.split("=", 1)
            environment[key] = value
    if environment.get("DATABASE_DSN"):
        raise BackupError("custom DATABASE_DSN is not supported by online backup")
    if environment.get("DATA_DIR") != "/app/data":
        raise BackupError(f"unexpected DATA_DIR: {environment.get('DATA_DIR')}")
    return data_dir


def source_metadata(source_db):
    try:
        stat = source_db.stat()
        connection = sqlite3.connect(
            source_db.resolve().as_uri() + "?mode=ro", uri=True, timeout=30
        )
    except OSError as error:
        raise BackupError(f"cannot open source database: {error}") from error
    try:
        pragmas = {}
        for name in (
            "page_size",
            "page_count",
            "schema_version",
            "application_id",
            "user_version",
        ):
            pragmas[name] = connection.execute(f"PRAGMA {name}").fetchone()[0]
    except sqlite3.Error as error:
        raise BackupError(f"source database metadata failed: {error}") from error
    finally:
        connection.close()
    logical_size = pragmas["page_size"] * pragmas["page_count"]
    return {
        "stat": stat,
        "source": {
            "path": str(source_db),
            "size": stat.st_size,
            "logical_size": logical_size,
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "page_size": pragmas["page_size"],
            "schema_version": pragmas["schema_version"],
            "application_id": pragmas["application_id"],
            "user_version": pragmas["user_version"],
        },
    }


def verify_free_space(root, required):
    try:
        usage = os.statvfs(root)
    except OSError as error:
        raise BackupError(f"cannot inspect backup filesystem: {error}") from error
    free = usage.f_bavail * usage.f_frsize
    if free <= required * 2:
        raise BackupError(
            f"insufficient free space on persistent disk: {free} bytes free, "
            f"need more than {required * 2} bytes for a {required}-byte source"
        )


def backup(root, data_dir):
    source_db = data_dir / "gpt-load.db"
    source_info = source_metadata(source_db)["source"]
    parent = root / BACKUP_PARENT
    disk = parent if parent.exists() else root
    if subprocess.check_output(
        ["findmnt", "-n", "-o", "FSTYPE", "-T", str(disk)], text=True
    ).strip() in ("tmpfs", "ramfs"):
        raise BackupError("backup requires persistent disk")
    verify_free_space(disk, source_info["logical_size"])
    parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    now = utc_now()
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    final = parent / f"gpt-load-online-{stamp}-{os.getpid()}"
    with tempfile.TemporaryDirectory(dir=parent, prefix=".staging-") as tmp:
        stage = Path(tmp)
        for name in STATE_FILES + OPTIONAL_STATE_FILES:
            if name in STATE_FILES or (data_dir / name).is_file():
                shutil.copyfile(data_dir / name, stage / name)
        snapshot = stage / "snapshot.db"
        with (
            closing(
                sqlite3.connect(source_db.as_uri() + "?mode=ro", uri=True, timeout=30)
            ) as db,
            closing(sqlite3.connect(snapshot)) as dest,
        ):
            db.backup(dest)
            if dest.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise BackupError("snapshot integrity_check failed")
        verify_keys(data_dir, stage)
        manifest = {
            "created_at": now.isoformat(),
            "integrity_check": "ok",
            "source_db": source_info,
            "size": snapshot.stat().st_size,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest))
        stage.rename(final)
    current = parent / CURRENT_NAME
    previous = current.resolve() if current.is_symlink() else None
    pointer = parent / f".CURRENT.{os.getpid()}"
    pointer.symlink_to(final.name)
    pointer.replace(current)
    if (
        previous
        and previous.parent == parent
        and previous.name.startswith("gpt-load-online-")
        and previous != final
    ):
        shutil.rmtree(previous)
    print(
        json.dumps(
            {
                "status": "ok",
                "snapshot": str(final),
                "current": str(parent / CURRENT_NAME),
            }
        )
    )


def verify_keys(data_dir, snapshot):
    for name in STATE_FILES:
        contents = (snapshot / name).read_bytes()
        if not contents or contents != (data_dir / name).read_bytes():
            raise BackupError(f"key mismatch: {name}")


def deploy_check(root, data_dir):
    parent = root / BACKUP_PARENT
    current = parent / CURRENT_NAME
    if not current.is_symlink():
        raise BackupError(f"missing published snapshot: {current}")
    snapshot = current.resolve()
    if snapshot.parent != parent or not snapshot.is_dir():
        raise BackupError(f"invalid CURRENT symlink target: {snapshot}")
    manifest = json.loads((snapshot / "manifest.json").read_text())
    if manifest.get("integrity_check") != "ok":
        raise BackupError("invalid snapshot manifest")

    age = (utc_now() - parse_timestamp(manifest["created_at"])).total_seconds()
    if age > MAX_AGE_SECONDS or age < -60:
        raise BackupError(
            f"snapshot is outside the 24 hour validity window: {age:.0f}s"
        )

    metadata = source_metadata(data_dir / "gpt-load.db")
    info = metadata["source"]
    recorded = manifest.get("source_db", {})
    for key in (
        "path",
        "device",
        "inode",
        "page_size",
        "schema_version",
        "application_id",
        "user_version",
    ):
        if recorded.get(key) != info[key]:
            raise BackupError(f"snapshot database identity mismatch: {key}")

    verify_keys(data_dir, snapshot)
    if (
        not manifest["size"]
        or (snapshot / "snapshot.db").stat().st_size != manifest["size"]
    ):
        raise BackupError("snapshot size mismatch")
    print(
        json.dumps(
            {
                "valid": True,
                "snapshot": snapshot.name,
                "created_at": manifest["created_at"],
                "age_seconds": int(age),
            }
        )
    )


def main(argv):
    if len(argv) > 1 or (len(argv) == 1 and argv[0] not in ("--deploy-check",)):
        print(USAGE, file=sys.stderr)
        return 2
    os.umask(0o077)
    root = Path.cwd()
    inherited = os.environ.get("DEPLOY_LOCK_FD") if argv else None
    with (
        os.fdopen(int(inherited), "a") if inherited else (root / LOCK_NAME).open("a+")
    ) as lock:
        if not os.path.samestat(os.fstat(lock.fileno()), (root / LOCK_NAME).stat()):
            raise BackupError("invalid backup lock")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BackupError(f"backup lock is held: {root / LOCK_NAME}") from error
        data_dir = inspect_container()
        if "--deploy-check" in argv:
            deploy_check(root, data_dir)
        else:
            backup(root, data_dir)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (
        BackupError,
        KeyError,
        ValueError,
        OSError,
        sqlite3.Error,
        subprocess.SubprocessError,
    ) as error:
        print(f"online backup: {error}", file=sys.stderr)
        sys.exit(1)
