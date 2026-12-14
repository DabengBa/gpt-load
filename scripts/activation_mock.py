#!/usr/bin/env python3
import json
import os
import subprocess
import sys
from pathlib import Path


def litestream_output(args):
    subcommand = args[0] if args else ""
    version = os.environ.get(
        "SIDECAR_VERSION", os.environ.get("LITE_VERSION", "v0.5.18")
    )
    db = os.environ["DEPLOY_LITESTREAM_DB"]
    replica = os.environ.get("LITE_REPLICA_TYPE", "file")
    databases_json = os.environ.get(
        "LITE_DATABASES", '{"path": "' + db + '", "replica": "' + replica + '"}'
    )
    fixed_output = {
        "version": version,
        "info": '{"version":"' + version + '","database_count":1}',
        "databases": databases_json,
        "status": '[{"database":"'
        + db
        + '","status":"ok","local_txid":"000000000000002a","wal_size":"0 B"}]',
    }
    if subcommand in fixed_output:
        print(fixed_output[subcommand])
    elif subcommand == "sync":
        if os.environ.get("LITE_FAIL_SYNC", "0") == "1":
            print("injected sync failure", file=sys.stderr)
            sys.exit(73)
        txid = os.environ.get("LITE_TXID", "42")
        replica_txid = os.environ.get("LITE_REPLICA_TXID", txid)
        print(
            '{\n  "db_path": "'
            + db
            + '",\n  "txid": '
            + txid
            + ',\n  "replica_txid": '
            + replica_txid
            + ',\n  "duration_ms": 1\n}'
        )
    elif subcommand == "restore":
        if os.environ.get("LITE_CONFIG_HAS_DB") == "0":
            sys.exit(1)
        if "-dry-run" in args:
            max_txid = (
                args[args.index("-txid") + 1] if "-txid" in args else "000000000000002a"
            )
            print(
                '{"source":"'
                + db
                + '","target_path":"","replica": "'
                + replica
                + '", "min_txid":"1","max_txid":"'
                + max_txid
                + '","files":[]}'
            )
        else:
            print(
                '{"db_path":"'
                + db
                + '","replica":"'
                + replica
                + '","txid":"000000000000002a","duration_ms":1,"integrity_check":"quick"}'
            )


def handle_inspect(args):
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
                print(
                    os.environ.get(
                        "SIDECAR_CONFIG", os.environ["DEPLOY_LITESTREAM_CONFIG"]
                    )
                )
            else:
                print(os.environ.get("DEPLOY_LITESTREAM_CONFIG"))
    elif any(".Destination" in arg for arg in args):
        print(
            os.environ["DATA_DIR"]
            if any(".Source" in arg for arg in args)
            else os.environ["VOLUME_NAME"]
        )
    elif any(".Config.Cmd" in arg for arg in args):
        print(os.environ.get("SIDECAR_CONFIG_FLAG", "-config"))
        print(os.environ.get("SIDECAR_CONFIG", os.environ["DEPLOY_LITESTREAM_CONFIG"]))
    elif any(".Config.Env" in arg for arg in args):
        print("DATA_DIR=/app/data")
        print(os.environ.get("APP_DSN", ""))
    elif any(".Id" in arg for arg in args):
        print(os.environ.get("OLD_CONTAINER_ID", "old-container-id-full-000000000000"))
    elif any(".State.Running" in arg for arg in args):
        print(
            "false"
            if Path(os.environ["RUNNING_STATE"]).read_text() == "stop"
            else "true"
        )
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


def handle_docker(args):
    if args[:2] == ["image", "inspect"]:
        if any("capture-storage" in arg for arg in args):
            print("" if os.environ["LEGACY_IMAGE"] == "1" else "separate")
            return
        if any("{{.Id}}" in arg for arg in args):
            print(os.environ["SERVER_IMAGE_ID"])
    elif args[0] == "run" and "migrate-capture-db" in args:
        sys.exit(int(os.environ["FAIL_MIGRATION"]))
    elif args and args[0] == "inspect":
        handle_inspect(args)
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
        elif (
            rest
            and rest[0]
            in {"litestream", os.environ.get("DEPLOY_LITESTREAM_BIN", "litestream")}
            or rest
            and rest[0].endswith("/litestream")
        ):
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
        listing = (
            os.environ.get("PS_STOPPED", "")
            if state == "stop"
            else os.environ.get("PS_CONTAINERS", "")
        )
        for container in listing.split(","):
            if container:
                print(container)
    sys.exit(0)


def handle_du(args):
    print("1\t" + os.environ["DATA_DIR"])


def handle_df(args):
    print("Avail")
    print("999999998")


def handle_findmnt(args):
    print(os.environ.get("BACKUP_FS", "ext4"))


def handle_curl(args):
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


def handle_sleep(args):
    pass


def main():
    name = Path(sys.argv[0]).name
    args = sys.argv[1:]
    with open(os.environ["COMMAND_LOG"], "a") as log:
        log.write(json.dumps([name, *args]) + "\n")
    if (
        name == "tar"
        and os.environ["FAIL_BACKUP"] == "1"
        and any(
            (arg.startswith("-") and "c" in arg)
            or (not arg.startswith("-") and arg.startswith("c"))
            or arg == "--create"
            for arg in args
        )
    ):
        # Fail creation only: listing an archive is not a backup failure.
        print("injected backup creation failure", file=sys.stderr)
        sys.exit(73)
    handlers = {
        "docker": handle_docker,
        "litestream": litestream_output,
        "du": handle_du,
        "df": handle_df,
        "findmnt": handle_findmnt,
        "curl": handle_curl,
        "sleep": handle_sleep,
    }
    if name in handlers:
        handlers[name](args)
        return
    real = json.loads(os.environ["REAL_COMMANDS"])[name]
    sys.exit(subprocess.run([real, *args], check=False).returncode)


if __name__ == "__main__":
    main()
