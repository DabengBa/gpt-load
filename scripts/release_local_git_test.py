"""Release orchestration tests; no GitHub, deployment, or network access."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location(
    "release_with_lm_detector", Path(__file__).with_name("release-with-lm-detector.py")
)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class LocalGitTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="release-test-")
        self.addCleanup(self.tmp.cleanup)
        self.backend = release.Backend(self.tmp.name)
        self.backend.root.mkdir()
        self.git("init", "-q", "-b", "dev")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")

    def git(self, *args):
        return subprocess.run(
            ["git", *args],
            cwd=self.backend.root,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout.strip()

    def test_update_recognizes_real_unstaged_git_status(self):
        source = self.backend.root / "internal/control/modeltrace_detector.go"
        source.parent.mkdir(parents=True)
        source.write_text(
            "// Data and SDK are pinned to upstream commit " + "a" * 40 + ".\n"
        )
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        source.write_text(
            "// Data and SDK are pinned to upstream commit " + "b" * 40 + ".\n"
        )
        real_run = self.backend.run

        def run(*args, **kwargs):
            if args[0] == "python3":
                return None
            return real_run(*args, **kwargs)

        self.backend.run = run
        self.assertTrue(self.backend.update())
        self.assertEqual(self.backend.upstream, "b" * 40)

    def test_resume_existing_matching_pr_without_push_or_rewrite(self):
        for relative in release.FILES:
            fixture = self.backend.root / relative
            fixture.parent.mkdir(parents=True, exist_ok=True)
            fixture.write_text("fixture\n")
        path = self.backend.root / "go.mod"
        path.write_text("base\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        base = self.git("rev-parse", "HEAD")
        path.write_text("updated\n")
        self.git("add", ".")
        self.git("commit", "-qm", "existing update")
        head = self.git("rev-parse", "HEAD")
        branch = release.PREFIX + "d" * 12
        self.git("branch", branch)
        remote = Path(self.tmp.name) / "remote.git"
        subprocess.run(
            ["git", "clone", "--bare", "-q", str(self.backend.root), str(remote)],
            check=True,
        )
        subprocess.run(
            ["git", "--git-dir", str(remote), "update-ref", "refs/heads/dev", base],
            check=True,
        )
        self.git("remote", "add", "origin", str(remote))
        self.git("reset", "--hard", base)
        path.write_text("updated\n")
        self.backend.upstream = "d" * 40
        self.backend.update_prs = Mock(
            return_value=[{"number": 42, "head": {"ref": branch}}]
        )
        pr = {
            "state": "OPEN",
            "isDraft": False,
            "baseRefName": "dev",
            "baseRefOid": base,
            "headRefName": branch,
            "headRefOid": head,
            "isCrossRepository": False,
            "headRepository": {"name": "gpt-load"},
            "headRepositoryOwner": {"login": "DabengBa"},
            "author": {"login": "operator"},
            "title": "Update lm-detector to " + "d" * 12,
            "body": release.pr_body("d" * 40),
        }
        self.backend.gh = Mock(
            side_effect=lambda *args: json.dumps(
                {"login": "operator"} if args == ("api", "user") else pr
            )
        )
        self.assertEqual(self.backend.open_pr(base), (42, head))
        self.assertEqual(self.git("rev-parse", "HEAD"), base)
        self.assertEqual(
            self.git("ls-remote", "origin", "refs/heads/" + branch).split()[0], head
        )
        for field, value in (
            ("body", "not ours"),
            ("baseRefOid", "e" * 40),
            ("author", {"login": "someone-else"}),
            ("headRefOid", "f" * 40),
        ):
            with self.subTest(field=field):
                original = pr[field]
                pr[field] = value
                with self.assertRaises(RuntimeError):
                    self.backend.open_pr(base)
                pr[field] = original
        path.write_text("different content\n")
        with self.assertRaisesRegex(RuntimeError, "tree"):
            self.backend.open_pr(base)

    def test_deploy_uses_archived_commit_not_dirty_checkout(self):
        script = self.backend.root / "scripts/deploy.sh"
        script.parent.mkdir()
        script.write_text(
            '#!/bin/sh\nprintf "%s %s %s" "$DEPLOY_COMMIT" "$DEPLOY_SHA" "$*" > "$RESULT"\n'
        )
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        commit = self.git("rev-parse", "HEAD")
        short = self.git("rev-parse", "--short", commit)
        script.write_text("exit 99\n")
        result = Path(self.tmp.name) / "result"
        with patch.dict(
            os.environ,
            {"RESULT": str(result), "DEPLOY_COMMIT": "wrong", "DEPLOY_SHA": "wrong"},
        ):
            self.backend.deploy(commit, "--prepare-only", None)
        self.assertEqual(result.read_text(), f"{commit} {short} dev --prepare-only")

    def test_shell_entry_reaches_gate_then_real_archived_deploy_without_recursion(self):
        scripts = self.backend.root / "scripts"
        scripts.mkdir()
        source = Path(__file__).parent
        shutil.copy(source / "deploy.sh", scripts / "deploy.sh")
        shutil.copy(
            source / "release-with-lm-detector.py",
            scripts / "release-with-lm-detector.py",
        )
        for name in ("release_common.py", "release_pull_requests.py"):
            shutil.copy(source / name, scripts / name)
        (scripts / "verify-built-image.py").write_text(
            "# intercepted by python3 stub\n"
        )
        self.git("add", ".")
        self.git("commit", "-qm", "target")
        commit = self.git("rev-parse", "HEAD")
        bindir = Path(self.tmp.name) / "bin"
        bindir.mkdir()
        stub = bindir / "stub"
        stub.write_text(f"""#!{sys.executable}
import importlib.util, io, json, os, pathlib, sys, tarfile
name = pathlib.Path(sys.argv[0]).name
args = sys.argv[1:]
with open(os.environ["EVENTS"], "a") as log:
    log.write(name + " " + " ".join(args) + "\\n")
if name == "python3" and args and args[0] == "-":
    code = sys.stdin.read()
    saved = sys.argv
    sys.argv = args
    try:
        exec(compile(code, "<stdin>", "exec"), dict(__name__="__main__"))
    finally:
        sys.argv = saved
elif name == "python3" and args and args[0].endswith("release-with-lm-detector.py"):
    sys.path.insert(0, str(pathlib.Path(args[0]).parent))
    spec = importlib.util.spec_from_file_location("release_gate", args[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def base(self):
        self.root = pathlib.Path(os.environ["TARGET_REPO"])
        return os.environ["TARGET_COMMIT"]
    def update(self):
        with open(os.environ["EVENTS"], "a") as log: log.write("upstream checked\\n")
        return False
    def confirm(self, commit):
        assert commit == os.environ["TARGET_COMMIT"]
    module.Backend.base = base
    module.Backend.update = update
    module.Backend.confirm_base = confirm
    sys.argv = [args[0], *args[1:]]
    module.main()
elif name == "docker":
    if args[:2] == ["image", "inspect"]:
        if any(x.startswith("sha256:") for x in args): sys.exit(1)
        print("sha256:" + "c" * 64)
    elif "load" in args:
        sys.stdin.buffer.read()
        print("Loaded image ID: sha256:" + "e" * 64)
    elif "save" in args:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            payload = json.dumps(dict(manifests=[dict(digest="sha256:" + "d" * 64)])).encode()
            info = tarfile.TarInfo("index.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
        sys.stdout.buffer.write(buffer.getvalue())
elif name == "ssh":
    if "uname -m" in args: print("x86_64")
    elif any(".Image" in x for x in args): print("sha256:" + "b" * 64)
    elif "docker save" in args: sys.stdout.buffer.write(b"image")
    elif "docker load" in args: sys.stdin.buffer.read()
""")
        stub.chmod(0o755)
        for name in ("python3", "docker", "ssh"):
            (bindir / name).symlink_to(stub)
        events = Path(self.tmp.name) / "events"
        env = dict(
            os.environ,
            PATH=str(bindir) + os.pathsep + os.environ["PATH"],
            TARGET_REPO=str(self.backend.root),
            TARGET_COMMIT=commit,
            EVENTS=str(events),
            DOCKER_HOST="unix:///var/run/docker.sock",
        )
        for key in ("DOCKER_CONTEXT", "DEPLOY_COMMIT", "DEPLOY_SHA", "DEPLOY_GATE_FD"):
            env.pop(key, None)
        result = subprocess.run(
            ["bash", str(scripts / "deploy.sh"), "dev", "--prepare-only"],
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = events.read_text()
        self.assertEqual(calls.count("release-with-lm-detector.py"), 1, calls)
        self.assertLess(calls.index("upstream checked"), calls.index("docker build"))
        self.assertIn("verify-built-image.py", calls)
        self.assertIn("docker load", calls)
        self.assertNotIn("bash -s", calls)
