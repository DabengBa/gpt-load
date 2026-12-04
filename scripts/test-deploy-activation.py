#!/usr/bin/env python3
"""Run the remote activation script without Docker or production files."""

import json
import os
from pathlib import Path

import shutil
import socket
import subprocess
import tempfile
import unittest


MOCK = r"""#!/usr/bin/env python3
import json
import os
from pathlib import Path
import subprocess
import sys


def litestream_output(args):
    subcommand = args[0] if args else ""
    version = os.environ.get("SIDECAR_VERSION", os.environ.get("LITE_VERSION", "v0.5.18"))
    db = os.environ["DEPLOY_LITESTREAM_DB"]
    replica = os.environ.get("LITE_REPLICA_TYPE", "file")
    databases_json = os.environ.get("LITE_DATABASES", '{"path": "' + db + '", "replica": "' + replica + '"}')
    if subcommand == "version":
        print(version)
    elif subcommand == "info":
        print('{"version":"' + version + '","database_count":1}')
    elif subcommand == "databases":
        print(databases_json)
    elif subcommand == "status":
        print('[{"database":"' + db + '","status":"ok","local_txid":"000000000000002a","wal_size":"0 B"}]')
    elif subcommand == "sync":
        if os.environ.get("LITE_FAIL_SYNC", "0") == "1":
            print("injected sync failure", file=sys.stderr)
            sys.exit(73)
        txid = os.environ.get("LITE_TXID", "42")
        replica_txid = os.environ.get("LITE_REPLICA_TXID", txid)
        print('{\n  "db_path": "' + db + '",\n  "txid": ' + txid +
              ',\n  "replica_txid": ' + replica_txid + ',\n  "duration_ms": 1\n}')
    elif subcommand == "restore":
        if os.environ.get("LITE_CONFIG_HAS_DB") == "0":
            sys.exit(1)
        if "-dry-run" in args:
            max_txid = args[args.index("-txid") + 1] if "-txid" in args else "000000000000002a"
            print('{"source":"' + db + '","target_path":"","replica": "' + replica +
                  '", "min_txid":"1","max_txid":"' + max_txid + '","files":[]}')
        else:
            print('{"db_path":"' + db + '","replica":"' + replica + '","txid":"000000000000002a","duration_ms":1,"integrity_check":"quick"}')


name = Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ["COMMAND_LOG"], "a") as log:
    log.write(json.dumps([name, *args]) + "\n")
if name == "docker":
    if args[:2] == ["image", "inspect"]:
        if any("{{.Id}}" in arg for arg in args):
            print(os.environ["SERVER_IMAGE_ID"])
    elif args and args[0] == "inspect":
        target = args[1] if len(args) > 1 else ""
        if target == os.environ.get("DEPLOY_LITESTREAM_CONTAINER", ""):
            if os.environ.get("SIDECAR_OK", "1") != "1":
                sys.exit(1)
            if any(".State.Running" in arg for arg in args):
                print("true")
            elif any(".Id" in arg for arg in args):
                print(os.environ.get("SIDECAR_ID", "sidecar-container-id"))
            elif any(".Image" in arg for arg in args):
                print(os.environ.get("SIDECAR_IMAGE_ID", "sha256:" + "f" * 64))
            elif any(".Mounts" in arg for arg in args):
                print(os.environ.get("SIDECAR_VOLUME", os.environ["VOLUME_NAME"]))
            elif any(".Config.Cmd" in arg for arg in args):
                print(os.environ.get("SIDECAR_CONFIG_FLAG", "-config"))
                if os.environ.get("SIDECAR_CONFIG_IN_CONTAINER", "0") == "1":
                    print(os.environ.get("SIDECAR_CONFIG", os.environ["DEPLOY_LITESTREAM_CONFIG"]))
                else:
                    print(os.environ.get("DEPLOY_LITESTREAM_CONFIG"))
        elif any(".Destination" in arg for arg in args):
            print(os.environ["DATA_DIR"] if any(".Source" in arg for arg in args)
                  else os.environ["VOLUME_NAME"])
        elif any(".Config.Cmd" in arg for arg in args):
            print(os.environ.get("SIDECAR_CONFIG_FLAG", "-config"))
            print(os.environ.get("SIDECAR_CONFIG", os.environ["DEPLOY_LITESTREAM_CONFIG"]))
        elif any(".Config.Env" in arg for arg in args):
            print("DATA_DIR=/app/data")
            print(os.environ.get("APP_DSN", ""))
        elif any(".Id" in arg for arg in args):
            print(os.environ.get("OLD_CONTAINER_ID", "old-container-id-full-000000000000"))
        elif any(".State.Running" in arg for arg in args):
            print("false" if Path(os.environ["RUNNING_STATE"]).read_text() == "stop" else "true")
        elif any(".Image" in arg for arg in args):
            print(os.environ["PRODUCTION_IMAGE"])
        else:
            sequence = os.environ.get("HEALTH_SEQUENCE", "")
            if sequence:
                path = Path(os.environ["HEALTH_SEQUENCE_FILE"])
                seen = int(path.read_text() or 0)
                values = sequence.split(",")
                print(values[min(seen, len(values) - 1)])
                path.write_text(str(seen + 1))
            else:
                print(os.environ["HEALTH_STATUS"])
    elif args and args[0] == "exec":
        rest = args[2:]
        if rest and rest[0] == "sh" and any("command -v" in arg for arg in rest):
            print("litestream")
            sys.exit(0)
        elif rest and rest[0] == "sh" and any("test -r" in arg for arg in rest):
            if os.environ.get("SIDECAR_DB", "") == "unauthorized":
                print("access denied", file=sys.stderr)
                sys.exit(1)
            sys.exit(0)
        elif rest and rest[0] == "sh" and any("test -S" in arg for arg in rest):
            if os.environ.get("SIDECAR_SOCKET", "1") != "1":
                print("socket missing", file=sys.stderr)
                sys.exit(1)
            sys.exit(0)
        elif rest and rest[0] in {"litestream", os.environ.get("DEPLOY_LITESTREAM_BIN", "litestream")} or rest and rest[0].endswith("/litestream"):
            litestream_output(rest[1:])
    elif args and args[0] == "logs":
        print("event=startup.ready")
    elif args and args[0] == "compose" and "up" in args:
        Path(os.environ["RUNNING_STATE"]).write_text("running")
    elif args and args[0] == "compose" and "stop" in args:
        Path(os.environ["RUNNING_STATE"]).write_text("stop")
    elif args and args[0] in {"stop", "start"}:
        Path(os.environ["RUNNING_STATE"]).write_text(args[0])
    elif args and args[0] == "ps" and any(arg.startswith("volume=") for arg in args):
        if os.environ.get("PS_FAIL", "0") == "1":
            print("docker ps failed", file=sys.stderr)
            sys.exit(1)
        state = Path(os.environ["RUNNING_STATE"]).read_text()
        listing = os.environ.get("PS_STOPPED", "") if state == "stop" else os.environ.get("PS_CONTAINERS", "")
        for container in listing.split(","):
            if container:
                print(container)
    sys.exit(0)
if name == "litestream":
    litestream_output(args)
    sys.exit(0)
if name == "tar" and os.environ["FAIL_BACKUP"] == "1":
    # Fail creation only: listing an archive is not a backup failure.
    if any((arg.startswith("-") and "c" in arg) or
           (not arg.startswith("-") and arg.startswith("c")) or
           arg == "--create" for arg in args):
        print("injected backup creation failure", file=sys.stderr)
        sys.exit(73)
if name == "du":
    print("1\t" + os.environ["DATA_DIR"])
elif name == "df":
    print("Avail")
    print("999999998")
elif name == "findmnt":
    print(os.environ.get("BACKUP_FS", "ext4"))
elif name == "curl":
    api = any("page_size=100" in arg or arg.endswith("page_size=100") for arg in args)
    if any("/api/" in arg for arg in args) and not api:
        print('{"code":0,"data":{"items":[]}}')
        sys.exit(0)
    if api and os.environ.get("API_CODE", "0") != "0":
        print('{"code":' + os.environ["API_CODE"] + ',"msg":"readiness failed"}')
    elif api:
        print('{"code":0,"data":{"items":[],"pagination":{"total_items":0}}}')
    else:
        sequence = os.environ.get("HEALTH_SEQUENCE", "")
        if sequence:
            path = Path(os.environ["HEALTH_SEQUENCE_FILE"])
            seen = int(path.read_text() or 0)
            values = sequence.split(",")
            health_status = values[min(seen, len(values) - 1)]
            path.write_text(str(seen + 1))
        else:
            health_status = os.environ["HEALTH_STATUS"]
        if health_status == "healthy":
            print('{"status":"ok","version":"' + os.environ["SERVED_VERSION"] + '"}')
        else:
            print('{"status":"' + health_status + '"}')
elif name == "sleep":
    pass
else:
    real = json.loads(os.environ["REAL_COMMANDS"])[name]
    sys.exit(subprocess.run([real, *args]).returncode)
"""


SERVER_IMAGE_ID = "sha256:" + "c" * 64
PREVIOUS_IMAGE = "sha256:" + "b" * 64
VERSION = "dev-abc1234"


class RemoteActivationTests(unittest.TestCase):
    def run_activation(
        self,
        fail_backup=False,
        image_id=SERVER_IMAGE_ID,
        production_image=PREVIOUS_IMAGE,
        served_version=VERSION,
        health="healthy",
        backup_fs="ext4",
        health_sequence="",
        fast_mode=False,
        fail_sync=False,
        txid="42",
        replica_txid=None,
        sidecar_ok=True,
        sidecar_volume=None,
        sidecar_db=None,
        sidecar_container="litestream-sidecar",
        sidecar_version="v0.5.18",
        config_text=None,
        api_code="0",
        s3_mode=False,
        app_dsn="",
        sidecar_socket=True,
        sidecar_config_path=None,
        sidecar_config_flag="-config",
        sidecar_config_in_container=False,
        ps_fail=False,
        ps_containers=None,
        ps_stopped=None,
    ):
        remote = Path(__file__).with_name("deploy-remote.sh").read_text()
        self.assertIn("/opt/gpt-load", remote)
        self.assertEqual(remote.count("/opt/gpt-load"), 1)

        with tempfile.TemporaryDirectory(prefix="deploy-activation-") as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            (data / "gpt-load.db").write_text("old database fixture\n")
            (data / "auth.key").write_text("local-auth-key\n")
            (data / "encryption.key").write_text("local-encryption-key\n")
            compose = root / "docker-compose.yml"
            original = "services:\n  gpt-load:\n    image: gpt-load:old\n"
            compose.write_text(original)
            commands = root / "commands.jsonl"
            commands.touch()
            state = root / "running"
            state.write_text("running")
            sequence_file = root / "health-sequence"
            sequence_file.write_text("0")
            socket_path = root / "litestream.sock"
            control_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            control_socket.bind(str(socket_path))
            os.chmod(socket_path, 0o600)
            control_socket.close()
            (root / "replica").mkdir()
            litestream_config = root / "litestream.yml"
            default_config = (
                "socket:\n"
                "  enabled: true\n"
                "  path: " + str(root / "litestream.sock") + "\n"
                "dbs:\n  - path: " + str(data / "gpt-load.db") + "\n"
                "    replica:\n      path: " + str(root / "replica") + "\n"
            )
            litestream_config.write_text(
                config_text if config_text is not None else default_config
            )
            bin_dir = root / "bin"
            bin_dir.mkdir()
            mock = bin_dir / "mock"
            mock.write_text(MOCK)
            mock.chmod(0o755)
            names = (
                "docker",
                "cp",
                "tar",
                "sed",
                "du",
                "df",
                "findmnt",
                "date",
                "mktemp",
                "curl",
                "sleep",
                "litestream",
                "stat",
                "readlink",
                "grep",
                "basename",
                "cat",
            )
            real = {name: shutil.which(name) for name in names}
            for name in names:
                (bin_dir / name).symlink_to(mock)
            environment = {
                **os.environ,
                "PATH": str(bin_dir) + os.pathsep + os.environ["PATH"],
                "TMPDIR": str(root),
                "COMMAND_LOG": str(commands),
                "DATA_DIR": str(data),
                # 生产卷名带版本后缀，硬编码默认卷名的脚本必须失败。
                "VOLUME_NAME": "gpt-load_gpt-load-data-ac7ddfe3",
                "RUNNING_STATE": str(state),
                "REAL_COMMANDS": json.dumps(real),
                "FAIL_BACKUP": "1" if fail_backup else "0",
                "SERVER_IMAGE_ID": image_id,
                "PRODUCTION_IMAGE": production_image,
                "SERVED_VERSION": served_version,
                "HEALTH_STATUS": health,
                "HEALTH_SEQUENCE": health_sequence,
                "HEALTH_SEQUENCE_FILE": str(sequence_file),
                "BACKUP_FS": backup_fs,
                "FAST_MODE": "1" if fast_mode else "0",
                "SIDECAR_OK": "1" if sidecar_ok else "0",
                "LITE_FAIL_SYNC": "1" if fail_sync else "0",
                "LITE_TXID": txid,
                "LITE_REPLICA_TXID": replica_txid if replica_txid is not None else txid,
                "DEPLOY_LITESTREAM_DB": "/app/data/gpt-load.db",
                "DEPLOY_LITESTREAM_CONFIG": str(litestream_config),
                "DEPLOY_LITESTREAM_SOCKET": str(socket_path),
                "DEPLOY_LITESTREAM_CONTAINER": sidecar_container,
                "SIDECAR_VERSION": sidecar_version,
                "SIDECAR_DB": sidecar_db or "",
                "SIDECAR_SOCKET": "1" if sidecar_socket else "0",
                "SIDECAR_CONFIG": sidecar_config_path or str(litestream_config),
                "SIDECAR_CONFIG_FLAG": sidecar_config_flag,
                "SIDECAR_CONFIG_IN_CONTAINER": "1"
                if sidecar_config_in_container
                else "0",
                "APP_DSN": app_dsn,
                "LITE_REPLICA_TYPE": "s3" if s3_mode else "file",
                "SIDECAR_VOLUME": sidecar_volume or "gpt-load_gpt-load-data-ac7ddfe3",
                "LITE_CONFIG_HAS_DB": "1" if config_text is None else "0",
                "API_CODE": api_code,
                "PS_CONTAINERS": ",".join(
                    ps_containers
                    if ps_containers is not None
                    else [os.environ.get("SIDECAR_ID", "sidecar-container-id")]
                ),
                "PS_STOPPED": ",".join(ps_stopped or []),
                "PS_FAIL": "1" if ps_fail else "0",
            }
            remote = remote.replace("/opt/gpt-load", str(root))
            # argv 是本地验证通过的镜像 ID 与旧镜像；mock 报告的是服务器上的实际情况。
            result = subprocess.run(
                [
                    "bash",
                    "-s",
                    "--",
                    "gpt-load:new",
                    SERVER_IMAGE_ID,
                    PREVIOUS_IMAGE,
                    VERSION,
                    "fast" if fast_mode else "",
                    "30",
                    sidecar_config_path or str(litestream_config),
                    "/app/data/gpt-load.db",
                    str(socket_path),
                    sidecar_container,
                    "" if s3_mode else str(root / "replica"),
                ],
                input=remote,
                text=True,
                capture_output=True,
                env=environment,
                cwd=root,
                timeout=60,
            )
            events = [json.loads(line) for line in commands.read_text().splitlines()]
            return result, events, compose.read_text(), original, state.read_text()

    def event_index(self, events, predicate, label):
        matches = [i for i, event in enumerate(events) if predicate(event)]
        self.assertTrue(matches, f"missing {label}: {events}")
        return matches[0]

    @staticmethod
    def is_archive(event, operation):
        return event[0] == "tar" and any(
            arg == {"c": "--create", "t": "--list"}[operation]
            or (arg.startswith("-") and not arg.startswith("--") and operation in arg)
            or (not arg.startswith("-") and arg.startswith(operation))
            for arg in event[1:]
        )

    @staticmethod
    def is_switch(event):
        return event[0] == "sed" and any(arg.startswith("-i") for arg in event[1:])

    @staticmethod
    def is_up(event):
        return event[:2] == ["docker", "compose"] and "up" in event

    @staticmethod
    def is_stop(event):
        return (
            event[0] == "docker"
            and "gpt-load" in event
            and (event[1] == "stop" or (event[1] == "compose" and "stop" in event))
        )

    def test_success_stops_and_validates_backup_before_switch(self):
        result, events, compose, _, _ = self.run_activation()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        precheck = self.event_index(
            events, lambda e: e[:3] == ["docker", "image", "inspect"], "image precheck"
        )
        space = self.event_index(events, lambda e: e[0] == "df", "free-space precheck")
        stop = self.event_index(events, self.is_stop, "old container stop")
        backup = self.event_index(
            events, lambda e: self.is_archive(e, "c"), "backup creation"
        )
        validate = self.event_index(
            events, lambda e: self.is_archive(e, "t"), "backup validation"
        )
        switch = self.event_index(events, self.is_switch, "compose image switch")
        up = self.event_index(events, self.is_up, "new container start")
        self.assertLess(precheck, stop)
        self.assertLess(space, stop)
        self.assertLess(stop, backup)
        self.assertLess(backup, validate)
        self.assertLess(validate, switch)
        self.assertLess(switch, up)
        self.assertIn("image: gpt-load:new", compose)
        self.assertFalse(any(e[:2] == ["docker", "start"] for e in events))
        self.assertTrue(
            any(
                e[:2] == ["docker", "ps"]
                and "volume=gpt-load_gpt-load-data-ac7ddfe3" in e
                for e in events
            ),
            events,
        )

    def test_backup_failure_restarts_old_without_switching(self):
        result, events, compose, original, state = self.run_activation(fail_backup=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("injected backup creation failure", result.stderr)
        stop = self.event_index(events, self.is_stop, "old container stop")
        backup = self.event_index(
            events, lambda e: self.is_archive(e, "c"), "failed backup"
        )
        restart = self.event_index(
            events,
            lambda e: e[:2] == ["docker", "start"] and "gpt-load" in e,
            "old container recovery",
        )
        self.assertLess(stop, backup)
        self.assertLess(backup, restart)
        self.assertEqual(state, "start")
        self.assertEqual(compose, original)
        self.assertFalse(any(self.is_switch(e) for e in events), events)
        self.assertFalse(any(self.is_up(e) for e in events), events)

    def test_stale_production_image_is_rejected_before_stopping(self):
        # 验证用的旧镜像已经被替换：升级结论失效，必须在停写前拒绝。
        result, events, compose, original, _ = self.run_activation(
            production_image="sha256:" + "d" * 64
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("生产旧镜像在验证后被替换", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_server_image_must_be_the_locally_verified_one(self):
        result, events, compose, original, _ = self.run_activation(
            image_id="sha256:" + "e" * 64
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("服务器镜像 ID 与本地验证的镜像不一致", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_backup_on_a_memory_filesystem_is_rejected_before_stopping(self):
        # 内存盘上的归档不是恢复点。
        result, events, compose, original, _ = self.run_activation(backup_fs="tmpfs")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("不能作为恢复点", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_healthy_container_running_the_wrong_version_fails(self):
        result, events, compose, _, _ = self.run_activation(
            served_version="dev-0000000"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("目标版本未就绪", result.stderr)
        self.assertIn("image: gpt-load:new", compose)

    def test_slow_startup_beyond_two_minutes_is_still_accepted(self):
        result, events, compose, _, _ = self.run_activation(
            health_sequence=",".join(["starting"] * 29 + ["healthy"])
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("image: gpt-load:new", compose)

    def test_never_healthy_container_still_fails(self):
        result, events, compose, _, _ = self.run_activation(
            served_version="dev-0000000"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("目标版本未就绪", result.stderr)

    def test_default_path_uses_full_tar_and_short_readiness_polling(self):
        result, events, compose, _, _ = self.run_activation(
            health_sequence=",".join(["starting"] * 5 + ["healthy"])
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(any(self.is_archive(event, "c") for event in events))
        self.assertFalse(any(event[0] == "litestream" for event in events))
        sleeps = [event for event in events if event[0] == "sleep"]
        self.assertTrue(sleeps)
        self.assertTrue(all(event[1:] == ["1"] for event in sleeps), sleeps)
        self.assertTrue(
            any(event[0] == "curl" and "/health" in " ".join(event) for event in events)
        )

    def test_fast_path_sync_failure_restarts_old_without_switching(self):
        result, events, compose, original, state = self.run_activation(
            fast_mode=True, fail_sync=True
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("同步失败", result.stderr)
        stop = self.event_index(events, self.is_stop, "old container stop")
        sync = self.event_index(
            events, lambda e: e[3:5] == ["litestream", "sync"], "litestream sync"
        )
        restart = self.event_index(
            events,
            lambda e: e[:2] == ["docker", "start"] and "gpt-load" in e,
            "old container recovery",
        )
        self.assertLess(stop, sync)
        self.assertLess(sync, restart)
        self.assertEqual(state, "start")
        self.assertEqual(compose, original)
        self.assertFalse(any(self.is_switch(e) for e in events), events)
        self.assertFalse(any(self.is_up(e) for e in events), events)
        self.assertFalse(
            any(
                self.is_archive(e, "c") and not any("non-db-state" in arg for arg in e)
                for e in events
            ),
            events,
        )
        nondb = next(
            e
            for e in events
            if self.is_archive(e, "c") and "non-db-state" in " ".join(e)
        )
        self.assertIn("auth.key", nondb)
        self.assertIn("encryption.key", nondb)
        self.assertNotIn(".", nondb[2:-2])

    def test_fast_path_rejects_replica_txid_behind_local_txid(self):
        result, events, compose, original, state = self.run_activation(
            fast_mode=True, txid="42", replica_txid="41"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("replica_txid", result.stderr)
        self.event_index(
            events,
            lambda e: e[:2] == ["docker", "start"] and "gpt-load" in e,
            "old container recovery",
        )
        self.assertEqual(state, "start")
        self.assertEqual(compose, original)
        self.assertFalse(any(self.is_switch(e) for e in events), events)
        self.assertFalse(any(self.is_up(e) for e in events), events)

    def test_fast_path_success_orders_sync_before_switch_and_saves_restore_point(self):
        result, events, compose, _, state = self.run_activation(fast_mode=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        stop = self.event_index(events, self.is_stop, "old container stop")
        sync = self.event_index(
            events, lambda e: e[3:5] == ["litestream", "sync"], "litestream sync"
        )
        nondb = self.event_index(
            events, lambda e: self.is_archive(e, "c"), "non-DB state backup"
        )
        switch = self.event_index(events, self.is_switch, "compose image switch")
        up = self.event_index(events, self.is_up, "new container start")
        self.assertLess(stop, sync)
        self.assertLess(sync, switch)
        self.assertLess(switch, up)
        self.assertLess(nondb, switch)
        self.assertIn("image: gpt-load:new", compose)
        self.assertEqual(state, "running")
        self.assertFalse(
            any(e[:2] == ["docker", "compose"] and "restart" in e for e in events)
        )
        self.assertTrue(any(e[3:5] == ["litestream", "restore"] for e in events))
        self.assertTrue(
            any(event[0] == "curl" and "/health" in " ".join(event) for event in events)
        )
        self.assertTrue(
            all(event[1:] == ["1"] for event in events if event[0] == "sleep")
        )

    def test_fast_path_requires_running_preflighted_sidecar(self):
        result, events, compose, original, _ = self.run_activation(
            fast_mode=True, sidecar_ok=False
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("侧车", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_fast_path_accepts_old_container_as_only_pre_stop_writer(self):
        old_id = "old-container-id-full-000000000000"
        sidecar_id = "sidecar-container-id"
        result, events, compose, _, _ = self.run_activation(
            fast_mode=True,
            ps_containers=[old_id, sidecar_id],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compose, "services:\n  gpt-load:\n    image: gpt-load:new\n")
        self.assertFalse(any(self.is_switch(e) for e in events[:2]))

    def test_fast_path_ignores_transient_container_health_status(self):
        result, events, compose, _, _ = self.run_activation(
            fast_mode=True,
            health_sequence=",".join(["starting"] * 5 + ["healthy"]),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(
            any(event[:3] == ["docker", "inspect", "gpt-load"] for event in events)
        )
        health_curls = [
            event
            for event in events
            if event[0] == "curl" and any("/health" in arg for arg in event)
        ]
        self.assertTrue(health_curls)
        sleeps = [event for event in events if event[0] == "sleep"]
        self.assertEqual(len(sleeps), 6)
        self.assertIn("image: gpt-load:new", compose)

    def test_fast_path_uses_health_without_calling_authenticated_api(self):
        result, events, _, _, _ = self.run_activation(fast_mode=True, api_code="401")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("local-auth-key", result.stdout + result.stderr)
        self.assertFalse(any("/api/" in " ".join(event) for event in events), events)

    def test_up_recreates_only_gpt_load_without_replication_dependencies(self):
        result, events, _, _, _ = self.run_activation(fast_mode=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        ups = [event for event in events if self.is_up(event)]
        self.assertEqual(len(ups), 1)
        self.assertIn("--no-deps", ups[0])
        self.assertIn("gpt-load", ups[0])

    def test_fast_path_rejects_unknown_pre_stop_writer(self):
        sidecar_id = os.environ.get("SIDECAR_ID", "sidecar-container-id")
        result, events, compose, original, state = self.run_activation(
            fast_mode=True,
            ps_containers=[sidecar_id, "unknown-writer-full-id"],
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("写入者", result.stderr + result.stdout)
        self.assertFalse(any(self.is_stop(e) for e in events))
        self.assertEqual(compose, original)
        self.assertEqual(state, "running")

    def test_fast_path_rejects_unexpected_litestream_version(self):
        result, events, compose, original, _ = self.run_activation(
            fast_mode=True, sidecar_version="v0.4.0"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("v0.5.18", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_fast_path_rejects_sidecar_on_another_volume(self):
        result, events, compose, original, _ = self.run_activation(
            fast_mode=True, sidecar_volume="other-volume"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("挂载", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_fast_path_rejects_config_for_another_database(self):
        result, events, compose, original, _ = self.run_activation(
            fast_mode=True,
            config_text="dbs:\n  - path: /somewhere/else.db\n    replica:\n      path: /tmp/replica\n",
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("数据库路径", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_fast_path_rejects_sidecar_that_is_not_authenticated_to_replica(self):
        result, events, compose, original, _ = self.run_activation(
            fast_mode=True, sidecar_db="unauthorized"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("实际数据库", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_fast_path_accepts_s3_replica_without_local_replica_dir(self):
        result, events, compose, original, _ = self.run_activation(
            fast_mode=True,
            s3_mode=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.event_index(
            events, lambda e: e[3:5] == ["litestream", "sync"], "litestream sync"
        )
        self.assertTrue(
            any(e[3:5] == ["litestream", "restore"] and "-dry-run" in e for e in events)
        )

    def test_fast_path_rejects_custom_app_dsn(self):
        result, events, _, original, _ = self.run_activation(
            fast_mode=True, app_dsn="DATABASE_DSN=file:/custom/gpt-load.db"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("自定义 DATABASE_DSN", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events))
        self.assertEqual(original, "services:\n  gpt-load:\n    image: gpt-load:old\n")

    def test_fast_path_uses_sidecar_config_path_and_socket(self):
        # 侧车配置在容器内；预检应按容器路径匹配配置并探测容器内 socket。
        result, events, _, _, _ = self.run_activation(
            fast_mode=True,
            sidecar_config_path="/etc/litestream/litestream.yml",
            sidecar_socket=True,
            sidecar_config_in_container=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(
            any(
                "litestream-sidecar" in e and any("test -S" in str(arg) for arg in e)
                for e in events
            ),
            events,
        )

    def test_fast_path_accepts_sidecar_long_config_flag(self):
        result, _, _, _, _ = self.run_activation(
            fast_mode=True, sidecar_config_flag="--config"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default_tar_fails_closed_when_docker_ps_fails(self):
        result, events, _, original, state = self.run_activation(ps_fail=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("无法确认数据卷写入者", result.stderr)
        self.assertFalse(any(self.is_archive(e, "c") for e in events), events)
        self.assertEqual(state, "start")
        self.assertEqual(original, "services:\n  gpt-load:\n    image: gpt-load:old\n")

    def test_fast_path_fails_closed_when_docker_ps_fails(self):
        result, events, _, original, state = self.run_activation(
            fast_mode=True, ps_fail=True
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("无法确认数据卷写入者", result.stderr)
        self.assertFalse(any(e[3:5] == ["litestream", "sync"] for e in events), events)
        # 预检发生在停写之前；此时旧容器没有被触碰。
        self.assertEqual(state, "running")
        self.assertEqual(original, "services:\n  gpt-load:\n    image: gpt-load:old\n")

    def test_fast_path_requires_target_version_and_sql_readiness(self):
        result, events, compose, _, _ = self.run_activation(
            fast_mode=True, served_version="dev-0000000", api_code="401"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("目标版本", result.stderr)
        self.assertIn("image: gpt-load:new", compose)

    def test_fast_path_accepts_slow_startup_with_one_second_polling(self):
        result, events, compose, _, _ = self.run_activation(
            fast_mode=True,
            health_sequence=",".join(["starting"] * 35 + ["healthy"]),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("image: gpt-load:new", compose)
        self.assertTrue(
            all(event[1:] == ["1"] for event in events if event[0] == "sleep")
        )


if __name__ == "__main__":
    unittest.main()
