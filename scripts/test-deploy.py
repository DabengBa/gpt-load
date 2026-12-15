"""Command-boundary deployment tests; no Docker daemon or SSH server required."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("deploy.sh").resolve()
REPO = SCRIPT.parent.parent
COMMIT = "a" * 40
SHORT = "abc1234"
VERSION = "dev-" + SHORT

STUB = (
    f"""#!{sys.executable}
import io, json, os, sys, pathlib, tarfile

name = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ["CALLS"], "a") as log:
    log.write(name + " " + " ".join(args) + "\\n")
def handle_docker():
    if args[:2] == ["context", "inspect"]: print("unix:///var/run/docker.sock")
    if "build" in args: sys.stdin.buffer.read()
    if "build" in args and os.environ["FAIL"] == "build": sys.exit(1)
    if args[:2] == ["image", "inspect"]:
        # The previously deployed image is not cached locally: only its ID is known.
        if any(arg.startswith("sha256:") for arg in args): sys.exit(1)
        if os.environ["MISSING_IMAGE"] == "1": sys.exit(1)
        print("sha256:" + "c" * 64)
    if "save" in args:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            payload = json.dumps({{"manifests": [{{"digest": "sha256:" + "d" * 64}}]}}).encode()
            info = tarfile.TarInfo("index.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        sys.stdout.buffer.write(buffer.getvalue())
    if args == ["load"]:
        sys.stdin.buffer.read()
        print("Loaded image ID: sha256:" + "e" * 64)

def handle_ssh():
    if "uname -m" in args: print("x86_64")
    elif any(".Image" in arg for arg in args): print("sha256:" + "b" * 64)
    elif "docker save" in args or any(arg.startswith("docker save ") for arg in args): sys.stdout.buffer.write(b"image")
    elif "docker load" in args:
        sys.stdin.buffer.read()
        if os.environ["FAIL"] == "load": sys.exit(1)
    elif os.environ.get("SSH_REPARSE") == "1":
        sys.stdin.buffer.read()
        import subprocess
        subprocess.run(["bash", "-c", """
    + repr('bash() { printf "%s\\0" "$@" > "$REMOTE"; }; ')
    + f''' + " ".join(args[1:])], check=True)
    else:
        pathlib.Path(os.environ["REMOTE"]).write_text(sys.stdin.read())

def handle_curl():
    print('{{"status":"ok","version":"{VERSION}"}}')

def handle_python3():
    if args and args[0] == "-":
        code = sys.stdin.read()
        saved = sys.argv
        sys.argv = args
        try:
            exec(compile(code, "<stdin>", "exec"), {{"__name__": "__main__"}})
        finally:
            sys.argv = saved
        return
    if args and args[0].endswith("release-with-lm-detector.py") and os.environ["FAIL"] == "gate": sys.exit(73)
    if os.environ["FAIL"] == "verify": sys.exit(1)

handlers = {{"docker": handle_docker, "ssh": handle_ssh, "curl": handle_curl, "python3": handle_python3}}
handler = handlers.get(name)
if handler is not None:
    handler()
'''
)


class DeployTest(unittest.TestCase):
    def test_online_mode_reaches_remote(self):
        result, _, remote = self.run_deploy(
            extra_env={"DEPLOY_BACKUP_MODE": "online", "SSH_REPARSE": "1"}
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(remote.split("\0")[6], "online")

    def test_ssh_argv_reparse_preserves_empty_fast_mode_and_contract(self):
        # 远端 bash 会重新解析 ssh 命令行的 argv；空值不能被折叠或吞掉后续参数。
        env = {
            "DEPLOY_LITESTREAM_MODE": "fast",
            "DEPLOY_LITESTREAM_CONFIG": "/srv/custom config/litestream.yml",
            "DEPLOY_LITESTREAM_DB": "/srv/data/gpt-load.db",
            "DEPLOY_LITESTREAM_SOCKET": "/srv/litestream.sock",
            "DEPLOY_LITESTREAM_CONTAINER": "litestream-sidecar",
            "DEPLOY_LITESTREAM_TIMEOUT": "7",
        }
        result, calls, remote = self.run_deploy(extra_env={**env, "SSH_REPARSE": "1"})
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = [
            "gpt-load:" + VERSION,
            "sha256:" + "d" * 64,
            "sha256:" + "b" * 64,
            VERSION,
            "fast",
            "7",
            env["DEPLOY_LITESTREAM_CONFIG"],
            env["DEPLOY_LITESTREAM_DB"],
            env["DEPLOY_LITESTREAM_SOCKET"],
            env["DEPLOY_LITESTREAM_CONTAINER"],
            "",
        ]
        self.assertEqual(remote.split("\0")[:-1], ["-s", "--", *expected], calls)

        empty_result, empty_calls, empty_remote = self.run_deploy(
            extra_env={"SSH_REPARSE": "1"}
        )
        self.assertEqual(empty_result.returncode, 0, empty_result.stderr)
        self.assertEqual(
            empty_remote.split("\0")[:-1],
            [
                "-s",
                "--",
                *expected[:4],
                "",
                "",
                "/etc/litestream/litestream.yml",
                "/app/data/gpt-load.db",
                "/app/data/.litestream.sock",
                "litestream-sidecar",
                "",
            ],
            empty_calls,
        )

    def run_deploy(
        self, fail="", endpoint="unix:///var/run/docker.sock", extra_env=None
    ):
        return self.run_script(fail, endpoint, [], internal=True, extra_env=extra_env)

    def run_script(
        self,
        fail="",
        endpoint="unix:///var/run/docker.sock",
        args=(),
        missing_image=False,
        internal=False,
        inherited_commit=False,
        extra_env=None,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = root / "stub"
            stub.write_text(STUB)
            stub.chmod(0o755)
            for name in ("docker", "ssh", "curl", "python3"):
                (root / name).symlink_to(stub)
            env = dict(
                os.environ,
                DOCKER_HOST=endpoint,
                PATH=f"{root}:{os.environ['PATH']}",
                CALLS=str(root / "calls"),
                REMOTE=str(root / "remote"),
                FAIL=fail,
                MISSING_IMAGE="1" if missing_image else "0",
            )
            if extra_env:
                env.update(extra_env)
            env.pop("DOCKER_CONTEXT", None)
            env.pop("DEPLOY_COMMIT", None)
            env.pop("DEPLOY_SHA", None)
            env.pop("DEPLOY_GATE_FD", None)
            fds = ()
            if internal or inherited_commit:
                env["DEPLOY_COMMIT"] = COMMIT
                env["DEPLOY_SHA"] = SHORT
            if internal:
                read_fd, write_fd = os.pipe()
                os.write(write_fd, f"{COMMIT} {SHORT}\n".encode())
                os.close(write_fd)
                env["DEPLOY_GATE_FD"] = str(read_fd)
                fds = (read_fd,)
            try:
                result = subprocess.run(
                    ["bash", str(SCRIPT), *args],
                    env=env,
                    pass_fds=fds,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
            finally:
                if internal:
                    os.close(read_fd)
            log = root / "calls"
            calls = log.read_text() if log.exists() else ""
            remote = (root / "remote").read_text() if (root / "remote").exists() else ""
            return result, calls, remote

    def test_public_entry_delegates_all_modes_before_any_deployment(self):
        for args, suffix in (
            ((), ""),
            (("dev",), ""),
            (("dev", "--prepare-only"), " --prepare-only"),
            (("dev", "--activate-only", COMMIT), " --activate-only " + COMMIT),
        ):
            with self.subTest(args=args):
                result, calls, remote = self.run_script(args=args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(
                    "python3 "
                    + str(REPO / "scripts/release-with-lm-detector.py")
                    + suffix,
                    calls,
                )
                self.assertNotIn("docker ", calls)
                self.assertEqual(remote, "")

    def test_gate_failure_blocks_deployment(self):
        result, calls, remote = self.run_script(fail="gate", args=("dev",))
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("docker ", calls)
        self.assertEqual(remote, "")

    def test_public_entry_rejects_other_branches(self):
        for branch in ("main", "feature/test"):
            with self.subTest(branch=branch):
                result, calls, remote = self.run_script(args=(branch,))
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("python3 ", calls)
                self.assertNotIn("docker ", calls)
                self.assertEqual(remote, "")

    def test_inherited_internal_commit_cannot_skip_gate(self):
        result, calls, remote = self.run_script(args=("dev",), inherited_commit=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("禁止绕过发布前同步门禁", result.stderr)
        self.assertNotIn("docker ", calls)
        self.assertEqual(remote, "")

    def test_local_build_then_load_then_switch(self):
        result, calls, remote = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--platform linux/amd64", calls)
        self.assertLess(calls.index("docker build"), calls.index("docker load"))
        self.assertIn("docker compose", remote)
        self.assertNotIn("docker build", remote)
        self.assertNotIn("git ", remote)
        self.assertIn("--no-build --pull never", remote)
        syntax = subprocess.run(
            ["bash", "-n"], input=remote, text=True, capture_output=True, check=False
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

    def test_build_failure_does_not_upload_or_switch(self):
        result, calls, remote = self.run_deploy("build")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("docker load", calls)
        self.assertEqual(remote, "")

    def test_verification_failure_does_not_upload_or_stop_production(self):
        result, calls, remote = self.run_deploy("verify")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("verify-built-image.py", calls)
        self.assertNotIn("docker save gpt-load:", calls)
        self.assertEqual(remote, "")

    def test_verification_precedes_upload(self):
        result, calls, _ = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        # The old image is fetched from the server and loaded before verification.
        self.assertIn("docker save 'sha256:", calls)
        self.assertIn("docker load", calls)
        self.assertIn("--previous-image sha256:" + "e" * 64, calls)
        self.assertLess(
            calls.index("docker build"), calls.index("verify-built-image.py")
        )
        # Only the verified image is uploaded to the server.
        self.assertLess(
            calls.index("verify-built-image.py"), calls.index("docker save gpt-load:")
        )

    def test_internal_validation_uses_its_own_tree(self):
        result, calls, _ = self.run_deploy()
        self.assertEqual(result.returncode, 0, result.stderr)
        # The separate release integration test verifies the archive boundary.
        verify = [
            line.split()
            for line in calls.splitlines()
            if "verify-built-image.py" in line
        ]
        self.assertEqual(len(verify), 1, calls)
        self.assertEqual(verify[0][1], str(REPO / "scripts/verify-built-image.py"))
        self.assertIn("--expected-version " + VERSION, calls)

    def test_prepare_only_verifies_and_uploads_but_does_not_switch(self):
        result, calls, remote = self.run_script(
            args=("dev", "--prepare-only"), internal=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertLess(
            calls.index("docker build"), calls.index("verify-built-image.py")
        )
        self.assertLess(
            calls.index("verify-built-image.py"), calls.index("docker save gpt-load:")
        )
        self.assertEqual(remote, "")

    def test_activate_only_still_verifies_before_switching(self):
        # 切换不是绕开验证的捷径：必须重新验证本地镜像，且不上传、不构建。
        result, calls, remote = self.run_script(
            args=("dev", "--activate-only", COMMIT), internal=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("docker build", calls)
        self.assertNotIn("ssh vps-kl docker load", calls)
        self.assertIn("verify-built-image.py", calls)
        self.assertIn("docker compose", remote)

    def test_internal_activate_refuses_a_different_prepared_commit(self):
        result, calls, remote = self.run_script(
            args=("dev", "--activate-only", "b" * 40), internal=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("远端分支已变化", result.stderr)
        # 固定提交与准备时的提交不匹配，不能构建、上传或切换。
        self.assertEqual(
            [line for line in calls.splitlines() if not line.startswith("git")], []
        )
        self.assertEqual(remote, "")

    def test_activate_only_refuses_when_the_image_is_missing_locally(self):
        result, calls, remote = self.run_script(
            args=("dev", "--activate-only", COMMIT), missing_image=True, internal=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("本地没有待切换镜像", result.stderr)
        self.assertNotIn("verify-built-image.py", calls)
        self.assertEqual(remote, "")

    def test_load_failure_does_not_switch(self):
        result, calls, remote = self.run_deploy("load")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("docker load", calls)
        self.assertEqual(remote, "")

    def test_remote_docker_daemon_is_rejected(self):
        result, calls, remote = self.run_deploy(endpoint="ssh://vps-kl")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("docker build", calls)
        self.assertEqual(remote, "")


if __name__ == "__main__":
    unittest.main()
