#!/usr/bin/env python3
"""Integration tests for scripts/online-backup.py."""

import fcntl
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("online-backup.py")
REQUIRED_FILES = ("snapshot.db", "auth.key", "encryption.key", "manifest.json")
LOCK_NAME = ".sqlite-backup.lock"


def docker_inspect_script():
    return """#!/usr/bin/env python3
import json, os, sys
command = sys.argv[1:]
if command != ['inspect', 'gpt-load']:
    sys.exit(2)
print(json.dumps([{
    'State': {'Running': True},
    'Mounts': [{'Destination': '/app/data', 'Source': os.environ['FAKE_DATA_DIR']}],
    'Config': {'Env': [item for item in [
        'DATA_DIR=' + os.environ.get('FAKE_DATA_DIR_ENV', '/app/data'),
        'DATABASE_DSN=' + os.environ.get('FAKE_DATABASE_DSN', ''),
    ] if item and not item.endswith('=')]},
}]))
"""


def make_db(path, rows=25):
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, value TEXT)")
        connection.executemany(
            "INSERT INTO items(value) VALUES (?)", ((f"row-{i}",) for i in range(rows))
        )
        connection.commit()
        return connection
    except BaseException:
        connection.close()
        raise


class OnlineBackupIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="gpt-load-online-backup-test-")
        self.root = Path(self.tmp.name) / "opt" / "gpt-load"
        self.data = Path(self.tmp.name) / "volume" / "_data"
        self.root.mkdir(parents=True)
        self.data.mkdir(parents=True)
        self.bin = Path(self.tmp.name) / "bin"
        self.bin.mkdir()
        docker = self.bin / "docker"
        docker.write_text(docker_inspect_script())
        docker.chmod(0o755)
        self.env = {
            **os.environ,
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "FAKE_DATA_DIR": str(self.data),
        }
        self.writer = make_db(self.data / "gpt-load.db")
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.bind(str(self.data / ".online-backup.sock"))
        self.sock.listen()
        self.thread = threading.Thread(target=self.serve)
        self.thread.start()
        (self.data / "auth.key").write_bytes(b"auth-key\n")
        (self.data / "encryption.key").write_bytes(b"encryption-key\n")
        (self.data / "runtime-state.checkpoint.json").write_text('{"next":7}\n')

    def serve(self):
        while True:
            client, _ = self.sock.accept()
            with client:
                if self.stopping:
                    return
                db = sqlite3.connect(self.data / "gpt-load.db")
                try:
                    db.execute(
                        "VACUUM INTO ?", (str(self.data / ".online-snapshot.db"),)
                    )
                    client.sendall(b"ok")
                except sqlite3.Error:
                    pass
                finally:
                    db.close()

    stopping = False

    def tearDown(self):
        self.stopping = True
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(self.sock.getsockname())
        self.thread.join()
        self.sock.close()
        try:
            self.writer.close()
        except sqlite3.Error:
            pass
        self.tmp.cleanup()

    def run_script(self, *args, env=None, cwd=None):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            check=False,
            cwd=cwd or self.root,
            env={**self.env, **(env or {})},
            text=True,
            capture_output=True,
            timeout=30,
        )

    def published(self):
        parent = self.root / "online-backups"
        return sorted(
            path
            for path in parent.iterdir()
            if path.is_dir() and path.name.startswith("gpt-load-online-")
        )

    def manifest(self, snapshot=None):
        snapshot = snapshot or (self.root / "online-backups" / "CURRENT").resolve()
        return json.loads((snapshot / "manifest.json").read_text())

    def test_backup_publishes_verified_snapshot_with_wal_contents_and_metadata(self):
        (self.data / "runtime-state.checkpoint.json").write_text('{"next":42}\n')

        result = self.run_script()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        snapshots = self.published()
        self.assertEqual(len(snapshots), 1, snapshots)
        self.assertRegex(snapshots[0].name, r"^gpt-load-online-\d{8}T\d{6}Z-\d+$")
        current = self.root / "online-backups" / "CURRENT"
        self.assertTrue(current.is_symlink())
        self.assertEqual(current.resolve(), snapshots[0])
        for name in REQUIRED_FILES:
            self.assertTrue((snapshots[0] / name).is_file(), name)
        self.assertTrue((snapshots[0] / "runtime-state.checkpoint.json").is_file())
        self.assertFalse(list((self.root / "online-backups").glob(".staging-*")))

        manifest = self.manifest(snapshots[0])
        self.assertEqual(manifest["integrity_check"], "ok")
        self.assertEqual(
            manifest["size"], (snapshots[0] / "snapshot.db").stat().st_size
        )
        self.assertEqual(manifest["source_db"]["path"], str(self.data / "gpt-load.db"))
        stat = (self.data / "gpt-load.db").stat()
        self.assertEqual(manifest["source_db"]["device"], stat.st_dev)
        self.assertEqual(manifest["source_db"]["inode"], stat.st_ino)

        connection = sqlite3.connect(
            f"file:{snapshots[0] / 'snapshot.db'}?mode=ro", uri=True
        )
        try:
            self.assertEqual(
                connection.execute("PRAGMA integrity_check").fetchone()[0], "ok"
            )
            self.assertEqual(
                connection.execute("SELECT count(*) FROM items").fetchone()[0], 25
            )
            self.assertEqual(
                connection.execute("SELECT value FROM items WHERE id=25").fetchone()[0],
                "row-24",
            )
        finally:
            connection.close()

    def test_rotation_replaces_only_after_success_and_keeps_last_verified(self):
        first = self.run_script()
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        before_name = (self.root / "online-backups" / "CURRENT").resolve().name
        before_digest = (
            self.root / "online-backups" / "CURRENT" / "snapshot.db"
        ).read_bytes()

        source = self.data / "gpt-load.db"
        self.writer.close()
        source.write_bytes(b"not sqlite\n")
        failed = self.run_script()
        self.assertNotEqual(failed.returncode, 0, failed.stdout)
        self.assertIn("gateway snapshot failed", failed.stderr)

        current = self.root / "online-backups" / "CURRENT"
        self.assertEqual(current.resolve().name, before_name)
        self.assertEqual((current / "snapshot.db").read_bytes(), before_digest)
        self.assertEqual(len(self.published()), 1)
        self.assertFalse(list((self.root / "online-backups").glob(".staging-*")))

        source.unlink()
        (self.data / ".online-snapshot.db").unlink(missing_ok=True)
        self.writer = make_db(source)
        valid = self.run_script()
        self.assertEqual(valid.returncode, 0, valid.stdout + valid.stderr)
        self.assertEqual(len(self.published()), 1)

    def test_lock_blocks_simultaneous_backup_and_deploy_check(self):
        lock_path = self.root / LOCK_NAME
        with lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            for args in ((), ("--deploy-check",)):
                result = self.run_script(*args)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("lock is held", result.stderr.lower())
            self.assertFalse((self.root / "online-backups").exists())

    def test_deploy_check_accepts_current_snapshot_and_detects_key_or_db_change(self):
        created = self.run_script()
        self.assertEqual(created.returncode, 0, created.stdout + created.stderr)

        checked = self.run_script("--deploy-check")
        self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
        payload = json.loads(checked.stdout)
        self.assertTrue(payload["valid"])
        # Preflight must not open the live SQLite recovery set, even read-only.
        guard = self.root / "sitecustomize.py"
        guard.write_text(
            "import sqlite3\ndef reject(*args, **kwargs): raise AssertionError('live SQLite opened')\nsqlite3.connect = reject\n"
        )
        guarded = self.run_script("--deploy-check", env={"PYTHONPATH": str(self.root)})
        self.assertEqual(guarded.returncode, 0, guarded.stderr)
        self.assertEqual(
            payload["snapshot"],
            (self.root / "online-backups" / "CURRENT").resolve().name,
        )

        (self.data / "auth.key").write_bytes(b"rotated-auth-key\n")
        changed_key = self.run_script("--deploy-check")
        self.assertNotEqual(changed_key.returncode, 0, changed_key.stdout)
        self.assertIn("key", changed_key.stderr.lower())
        (self.data / "auth.key").write_bytes(b"auth-key\n")

        self.writer.close()
        replacement = self.data / "gpt-load.db"
        replacement.rename(self.data / "previous.db")
        self.writer = make_db(replacement)
        changed_db = self.run_script("--deploy-check")
        self.assertNotEqual(changed_db.returncode, 0, changed_db.stdout)
        self.assertIn("database", changed_db.stderr.lower())

    def test_deploy_check_rejects_snapshot_older_than_24_hours(self):
        created = self.run_script()
        self.assertEqual(created.returncode, 0, created.stdout + created.stderr)
        snapshot = (self.root / "online-backups" / "CURRENT").resolve()
        manifest_path = snapshot / "manifest.json"
        manifest = self.manifest(snapshot)
        manifest["created_at"] = "2020-01-01T00:00:00Z"
        manifest_path.write_text(json.dumps(manifest))

        result = self.run_script("--deploy-check")
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("24", result.stderr)

    def test_rejects_custom_database_dsn_and_unexpected_data_dir(self):
        cases = [
            {"FAKE_DATABASE_DSN": "file:/custom.db"},
            {"FAKE_DATA_DIR_ENV": "/custom/data"},
        ]
        for case in cases:
            with self.subTest(case=case):
                result = self.run_script(env=case)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                expected = "DATABASE_DSN" if "FAKE_DATABASE_DSN" in case else "DATA_DIR"
                self.assertIn(expected, result.stderr)
                self.assertFalse((self.root / "online-backups").exists())

    def test_requires_more_than_twice_source_size_free_on_persistent_disk(self):
        site_dir = Path(self.tmp.name) / "sitecustomize"
        site_dir.mkdir()
        (site_dir / "sitecustomize.py").write_text(
            "import os\n"
            "_statvfs = os.statvfs\n"
            "def _fake(path):\n"
            "    r = _statvfs(path)\n"
            "    return os.statvfs_result((r.f_bsize, r.f_frsize, r.f_blocks, 1, 1, 0, 0, 0, 0, 0))\n"
            "os.statvfs = _fake\n"
        )
        env = {
            **self.env,
            "PYTHONPATH": f"{site_dir}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        }
        result = self.run_script(env=env)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("free space", result.stderr)
        self.assertFalse((self.root / "online-backups").exists())

    def test_deploy_check_reuses_activation_lock(self):
        self.assertEqual(self.run_script().returncode, 0)
        with (self.root / LOCK_NAME).open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            subprocess.run(
                [sys.executable, str(SCRIPT), "--deploy-check"],
                cwd=self.root,
                env={**self.env, "DEPLOY_LOCK_FD": str(lock.fileno())},
                pass_fds=(lock.fileno(),),
                check=True,
                capture_output=True,
                timeout=10,
            )
            self.assertNotEqual(self.run_script().returncode, 0)

    def test_deploy_check_rejects_missing_backup_key(self):
        self.assertEqual(self.run_script().returncode, 0)
        (self.published()[0] / "auth.key").unlink()
        self.assertNotEqual(self.run_script("--deploy-check").returncode, 0)

    def test_missing_optional_checkpoint_is_allowed(self):
        (self.data / "runtime-state.checkpoint.json").unlink()
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        snapshot = (self.root / "online-backups" / "CURRENT").resolve()
        self.assertFalse((snapshot / "runtime-state.checkpoint.json").exists())


if __name__ == "__main__":
    unittest.main()
