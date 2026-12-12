#!/usr/bin/env python3
"""Sync lm-detector into canonical dev before deploying a pinned dev commit."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from release_common import FILES, PREFIX, REPO, SHA, URL, pr_body
    from release_pull_requests import ReleasePullRequests

except ModuleNotFoundError as exc:
    if exc.name not in ["release_common", "release_pull_requests"]:
        raise
    from scripts.release_common import (
        FILES,
        PREFIX,
        REPO,
        SHA,
        URL,
        pr_body,
    )
    from scripts.release_pull_requests import ReleasePullRequests


def run_release(backend, mode, expected):
    base = backend.base()
    changed = backend.update()
    if changed:
        if mode == "--activate-only":
            raise RuntimeError(
                "upstream changed; prepare a new release before activation"
            )
        backend.validate()
        backend.confirm_base(base)
        number, head = backend.open_pr(base)
        commit = backend.merge(number, head, base)
        backend.confirm_merged(commit, base, head)
        backend.confirm_base(commit)
    else:
        backend.confirm_base(base)
        commit = base
    if mode == "--activate-only" and expected != commit:
        raise RuntimeError("prepared commit differs from current dev; prepare again")
    backend.deploy(commit, mode, expected)


class Backend(ReleasePullRequests):
    def __init__(self, directory):
        self.root = Path(directory) / "repo"
        self.archive = Path(directory) / "release"

    def run(self, *args, capture=False, cwd=None, env=None, timeout=None, pass_fds=()):
        return subprocess.run(
            args,
            cwd=cwd or self.root,
            env=env,
            check=True,
            text=True,
            timeout=timeout,
            pass_fds=pass_fds,
            stdout=subprocess.PIPE if capture else None,
        ).stdout

    def git(self, *args):
        return self.run("git", *args, capture=True).strip()

    def gh(self, *args):
        return self.run("gh", *args, capture=True, timeout=60).strip()

    def base(self):
        self.run(
            "git",
            "clone",
            "--quiet",
            "--single-branch",
            "--branch",
            "dev",
            "--no-tags",
            URL,
            str(self.root),
            cwd=self.root.parent,
        )
        return self.git("rev-parse", "HEAD")

    def update(self):
        self.run("python3", "scripts/test_update_lm_detector.py")
        self.run("python3", "scripts/update-lm-detector.py")
        status = self.run(
            "git", "status", "--porcelain=v1", "--untracked-files=all", capture=True
        ).rstrip("\n")
        if not status:
            return False
        for line in status.splitlines():
            if line[3:] not in FILES or line[:2] not in (" M", "??"):
                raise RuntimeError(f"unexpected update file/status: {line}")
        source = (self.root / "internal/control/modeltrace_detector.go").read_text()
        matches = re.findall(
            r"Data and SDK are pinned to upstream commit ([0-9a-f]{40})\.", source
        )
        if len(matches) != 1:
            raise RuntimeError("cannot identify unique updated upstream commit")
        self.upstream = matches[0]
        return True

    def validate(self):
        # The shell-entry test runs a nested release with its own temporary lock.
        with tempfile.TemporaryDirectory(prefix="deploy-tests-") as tmp:
            self.run("make", "test-deploy", env={**os.environ, "TMPDIR": tmp})
        for args in (
            ("go", "mod", "tidy", "-diff"),
            ("go", "vet", "./..."),
            ("go", "test", "-count=1", "./internal/control", "./internal/requestlog"),
            ("go", "build", "-o", str(self.root.parent / "gpt-load"), "."),
            ("git", "diff", "--check"),
        ):
            self.run(*args)

    def remote_dev(self):
        self.git("fetch", "--quiet", "origin", "refs/heads/dev")
        return self.git("rev-parse", "FETCH_HEAD")

    def confirm_base(self, base):
        if self.remote_dev() != base:
            raise RuntimeError("remote dev changed; restart release")

    def update_prs(self):
        pages = json.loads(
            self.gh(
                "api",
                "--paginate",
                "--slurp",
                f"repos/{REPO}/pulls?state=open&per_page=100",
            )
        )
        return [
            pr for page in pages for pr in page if pr["head"]["ref"].startswith(PREFIX)
        ]

    def open_pr(self, base):
        branch = PREFIX + self.upstream[:12]
        prs = self.update_prs()
        if prs:
            if len(prs) != 1:
                raise RuntimeError(
                    "existing lm-detector PR; resolve it manually and restart"
                )
            head = prs[0].get("head", {})
            if head.get("ref") != branch:
                raise RuntimeError(
                    "existing lm-detector PR; resolve it manually and restart"
                )
            return self.resume_pr(prs[0]["number"], base, branch)
        probe = subprocess.run(
            [
                "git",
                "ls-remote",
                "--exit-code",
                "--heads",
                "origin",
                "refs/heads/" + branch,
            ],
            cwd=self.root,
            stdout=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            raise RuntimeError(f"remote branch {branch} exists; resolve it manually")
        if probe.returncode != 2:
            raise RuntimeError("failed to check remote branch")
        self.run("git", "switch", "-c", branch)
        self.run("git", "add", "--", *FILES)
        self.run(
            "git",
            "-c",
            "user.name=gpt-load release",
            "-c",
            "user.email=gpt-load-release@users.noreply.github.com",
            "commit",
            "-m",
            f"chore: update lm-detector to {self.upstream[:12]}",
        )
        head = self.git("rev-parse", "HEAD")
        self.confirm_base(base)
        # Empty expected value is a create-only compare-and-swap, including
        # when a concurrent writer creates a fast-forwardable branch.
        self.run(
            "git",
            "push",
            f"--force-with-lease=refs/heads/{branch}:",
            "origin",
            f"HEAD:refs/heads/{branch}",
        )
        print(
            f"Pushed {branch}; if a later step fails, inspect this branch and any PR manually.",
            flush=True,
        )
        self.run(
            "gh",
            "pr",
            "create",
            "--repo",
            REPO,
            "--base",
            "dev",
            "--head",
            branch,
            "--title",
            f"Update lm-detector to {self.upstream[:12]}",
            "--body",
            pr_body(self.upstream),
        )
        prs = self.update_prs()
        if len(prs) != 1 or prs[0]["head"]["ref"] != branch:
            raise RuntimeError("concurrent lm-detector PR detected; resolve manually")
        return prs[0]["number"], head

    def confirm_merged(self, commit, base, head):
        if self.remote_dev() != commit:
            raise RuntimeError("dev changed after merge; restart release")
        parents = self.git("show", "-s", "--format=%P", commit).split()
        if parents != [base, head]:
            raise RuntimeError(
                "merged PR used a different base or head; restart release"
            )

    def deploy(self, commit, mode, expected):
        # Execute the exact checked commit's own deploy script, as deploy.sh does
        # after its fetch. Do not re-fetch a different tip between gate and build.
        self.archive.mkdir()
        with subprocess.Popen(
            ["git", "archive", commit], cwd=self.root, stdout=subprocess.PIPE
        ) as archive:
            try:
                subprocess.run(
                    ["tar", "-x", "-C", str(self.archive)],
                    stdin=archive.stdout,
                    check=True,
                )
            finally:
                archive.stdout.close()
            if archive.wait() != 0:
                raise RuntimeError("git archive failed")
        env = os.environ.copy()
        env["DEPLOY_COMMIT"] = commit
        env["DEPLOY_SHA"] = self.git("rev-parse", "--short", commit)
        args = ["bash", str(self.archive / "scripts/deploy.sh"), "dev"]
        if mode != "all":
            args.append(mode)
        if expected:
            args.append(expected)
        print(f"Deploying verified dev commit {commit}", flush=True)
        read_fd, write_fd = os.pipe()
        try:
            os.write(write_fd, f"{commit} {env['DEPLOY_SHA']}\n".encode())
        finally:
            os.close(write_fd)
        try:
            env["DEPLOY_GATE_FD"] = str(read_fd)
            self.run(*args, cwd=self.archive, env=env, pass_fds=(read_fd,))
        finally:
            os.close(read_fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare-only", action="store_true")
    group.add_argument("--activate-only", metavar="COMMIT")
    args = parser.parse_args()
    if args.activate_only and not SHA.fullmatch(args.activate_only):
        parser.error("--activate-only requires the full 40-character commit SHA")
    mode = (
        "--prepare-only"
        if args.prepare_only
        else "--activate-only"
        if args.activate_only
        else "all"
    )
    lock = Path(tempfile.gettempdir()) / f"gpt-load-release-{os.getuid()}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix="gpt-load-release-") as directory:
            run_release(Backend(directory), mode, args.activate_only)


if __name__ == "__main__":
    try:
        main()
    except (
        RuntimeError,
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
    ) as error:
        print(f"Release stopped: {error}", file=sys.stderr)
        sys.exit(1)
