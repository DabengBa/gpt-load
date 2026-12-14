"""Run the remote activation script without Docker or production files."""

import json
import os
import shutil
import socket
import subprocess
import tempfile
import unittest
from pathlib import Path

MOCK = Path(__file__).with_name("activation_mock.py").read_text()


SERVER_IMAGE_ID = "sha256:" + "c" * 64
PREVIOUS_IMAGE = "sha256:" + "b" * 64
VERSION = "dev-abc1234"


def prepare_fixture(root, config_text):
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
    return (
        data,
        compose,
        original,
        commands,
        state,
        sequence_file,
        socket_path,
        litestream_config,
        bin_dir,
        real,
    )


def activation_environment(values):
    api_code = values["api_code"]
    app_dsn = values["app_dsn"]
    backup_fs = values["backup_fs"]
    bin_dir = values["bin_dir"]
    commands = values["commands"]
    config_text = values["config_text"]
    data = values["data"]
    fail_backup = values["fail_backup"]
    fail_sync = values["fail_sync"]
    fast_mode = values["fast_mode"]
    health = values["health"]
    health_sequence = values["health_sequence"]
    image_id = values["image_id"]
    litestream_config = values["litestream_config"]
    production_image = values["production_image"]
    ps_containers = values["ps_containers"]
    ps_fail = values["ps_fail"]
    ps_stopped = values["ps_stopped"]
    real = values["real"]
    replica_txid = values["replica_txid"]
    root = values["root"]
    s3_mode = values["s3_mode"]
    sequence_file = values["sequence_file"]
    served_version = values["served_version"]
    sidecar_config_flag = values["sidecar_config_flag"]
    sidecar_config_in_container = values["sidecar_config_in_container"]
    sidecar_config_path = values["sidecar_config_path"]
    sidecar_container = values["sidecar_container"]
    sidecar_db = values["sidecar_db"]
    sidecar_ok = values["sidecar_ok"]
    sidecar_socket = values["sidecar_socket"]
    sidecar_version = values["sidecar_version"]
    sidecar_volume = values["sidecar_volume"]
    socket_path = values["socket_path"]
    state = values["state"]
    txid = values["txid"]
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
        "SIDECAR_CONFIG_IN_CONTAINER": "1" if sidecar_config_in_container else "0",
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
    return environment


class ActivationSupport(unittest.TestCase):
    def run_activation(
        self,
        fail_backup=False,
        legacy=False,
        fail_migration=False,
        image_id=SERVER_IMAGE_ID,
        production_image=PREVIOUS_IMAGE,
        served_version=VERSION,
        health="healthy",
        backup_fs="ext4",
        health_sequence="",
        fast_mode=False,
        online_check=None,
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
            (
                data,
                compose,
                original,
                commands,
                state,
                sequence_file,
                socket_path,
                litestream_config,
                bin_dir,
                real,
            ) = prepare_fixture(root, config_text)
            environment = activation_environment(locals())
            environment["LEGACY_IMAGE"] = str(int(legacy))
            environment["FAIL_MIGRATION"] = str(int(fail_migration))
            if online_check is not None:
                (root / "scripts").mkdir()
                (root / "scripts/online-backup.py").write_text(
                    "import sys, pathlib\nassert sys.argv[1] == '--deploy-check'\n"
                    "assert pathlib.Path('running').read_text() == 'running'\n"
                    f"sys.exit({online_check})\n"
                )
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
                    "online"
                    if online_check is not None
                    else ("fast" if fast_mode else ""),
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
                check=False,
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
