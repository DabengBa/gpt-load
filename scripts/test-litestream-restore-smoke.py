#!/usr/bin/env python3
"""Local mocked checks for the restore point and cleanup sequence."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location(
    "litestream_smoke", Path(__file__).with_name("litestream-restore-smoke.py")
)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class LitestreamSmokeTests(unittest.TestCase):
    def test_first_txid_is_used_for_dry_run_and_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            keys = root / "keys.env"
            keys.touch()
            process = Mock()
            process.poll.return_value = None
            commands = []

            def command(args, **kwargs):
                commands.append(args)
                if args[1] == "version":
                    return Mock(stdout="v0.5.18")
                txid = "0000000000000001"
                if "-dry-run" in args:
                    return Mock(stdout=json.dumps({"max_txid": txid}))
                return Mock(
                    stdout=json.dumps({"txid": txid, "integrity_check": "quick"})
                )

            def popen(*args, **kwargs):
                (root / "litestream.sock").touch()
                return process

            connection = Mock()
            connection.execute.side_effect = [
                Mock(fetchone=Mock(return_value=("ok",))),
                Mock(fetchone=Mock(return_value=(3,))),
            ]
            context = Mock()
            context.__enter__ = Mock(return_value=connection)
            context.__exit__ = Mock(return_value=False)
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "smoke",
                        "--litestream",
                        "/tmp/litestream",
                        "--image",
                        "image",
                        "--root",
                        str(root),
                    ],
                ),
                patch.object(smoke.rehearsal, "check_root", return_value=root),
                patch.object(smoke.rehearsal, "make_env_file", return_value=keys),
                patch.object(
                    smoke.rehearsal,
                    "docker_start_args",
                    return_value=["docker", "run", "image"],
                ),
                patch.object(smoke.rehearsal, "command"),
                patch.object(smoke.rehearsal, "stop_container") as stop,
                patch.object(smoke, "command", side_effect=command),
                patch.object(smoke, "write_key"),
                patch.object(smoke, "wait_health", return_value={}),
                patch.object(smoke, "seed_group", return_value={}),
                patch.object(smoke, "force_checkpoint", return_value={}),
                patch.object(
                    smoke, "sync_point", side_effect=[{"txid": 1}, {"txid": 2}]
                ),
                patch.object(smoke.subprocess, "Popen", side_effect=popen),
                patch.object(smoke.sqlite3, "connect", return_value=context),
            ):
                smoke.main()
            restores = [args for args in commands if args[1] == "restore"]
            self.assertEqual(len(restores), 2)
            for args in restores:
                self.assertEqual(args[args.index("-txid") + 1], "0000000000000001")
            self.assertIn("-dry-run", restores[0])
            self.assertNotIn("-dry-run", restores[1])
            self.assertEqual(stop.call_count, 3)
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=5)
            self.assertFalse(keys.exists())

    def test_failure_after_process_start_still_cleans_up(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            keys = root / "keys.env"
            keys.touch()
            process = Mock()

            def popen(*args, **kwargs):
                (root / "litestream.sock").touch()
                return process

            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "smoke",
                        "--litestream",
                        "/tmp/litestream",
                        "--image",
                        "image",
                        "--root",
                        str(root),
                    ],
                ),
                patch.object(smoke.rehearsal, "check_root", return_value=root),
                patch.object(smoke.rehearsal, "make_env_file", return_value=keys),
                patch.object(
                    smoke.rehearsal,
                    "docker_start_args",
                    return_value=["docker", "run", "image"],
                ),
                patch.object(smoke.rehearsal, "command"),
                patch.object(smoke.rehearsal, "stop_container") as stop,
                patch.object(smoke, "command", return_value=Mock(stdout="v0.5.18")),
                patch.object(smoke, "write_key"),
                patch.object(smoke, "wait_health", return_value={}),
                patch.object(smoke, "seed_group", return_value={}),
                patch.object(
                    smoke,
                    "force_checkpoint",
                    side_effect=RuntimeError("checkpoint failed"),
                ),
                patch.object(smoke.subprocess, "Popen", side_effect=popen),
            ):
                with self.assertRaisesRegex(RuntimeError, "checkpoint failed"):
                    smoke.main()
            self.assertEqual(stop.call_count, 2)
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=5)
            self.assertFalse(keys.exists())


if __name__ == "__main__":
    unittest.main()
