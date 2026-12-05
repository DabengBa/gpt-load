"""Pull request validation, check polling and merge for the release gate."""

import json
import time

if __package__:
    from .release_common import EXPECTED_CHECKS, FILES, PREFIX, REPO, SHA, pr_body
else:
    from release_common import EXPECTED_CHECKS, FILES, PREFIX, REPO, SHA, pr_body


class ReleasePullRequests:
    def resume_pr(self, number, base, branch):
        pr = json.loads(
            self.gh(
                "pr",
                "view",
                str(number),
                "--repo",
                REPO,
                "--json",
                "state,isDraft,baseRefName,baseRefOid,headRefName,headRefOid,isCrossRepository,headRepository,headRepositoryOwner,author,title,body",
            )
        )
        login = json.loads(self.gh("api", "user"))["login"]
        head = pr["headRefOid"]
        if (
            pr["state"] != "OPEN"
            or pr["isDraft"]
            or pr["baseRefName"] != "dev"
            or pr["baseRefOid"] != base
            or pr["headRefName"] != branch
            or not SHA.fullmatch(head)
            or pr["isCrossRepository"]
            or (
                pr["headRepositoryOwner"]["login"] + "/" + pr["headRepository"]["name"]
            ).lower()
            != REPO.lower()
            or pr["author"]["login"].lower() != login.lower()
            or pr["title"] != f"Update lm-detector to {self.upstream[:12]}"
            or pr["body"] != pr_body(self.upstream)
        ):
            raise RuntimeError(
                "existing PR identity or content does not match; resolve manually"
            )
        # Compare the independently regenerated and validated complete tree, not just paths.
        self.run("git", "add", "--", *FILES)
        expected_tree = self.git("write-tree")
        self.git("fetch", "--quiet", "origin", "refs/heads/" + branch)
        if self.git("rev-parse", "FETCH_HEAD") != head:
            raise RuntimeError("existing PR head changed; resolve manually")
        if self.git("show", "-s", "--format=%P", head).split() != [base]:
            raise RuntimeError("existing PR parent differs from validated base")
        if self.git("rev-parse", head + "^{tree}") != expected_tree:
            raise RuntimeError("existing PR tree differs from validated update")
        self.confirm_base(base)
        return number, head

    def wait_checks(self, number, head, base):
        deadline = time.monotonic() + 1800
        while True:
            pr = json.loads(
                self.gh(
                    "pr",
                    "view",
                    str(number),
                    "--repo",
                    REPO,
                    "--json",
                    "headRefOid,baseRefOid,statusCheckRollup",
                )
            )
            if pr["headRefOid"] != head or pr["baseRefOid"] != base:
                raise RuntimeError("PR head or base changed while waiting for checks")
            checks = pr["statusCheckRollup"] or []
            # gh pr view queries only the first 100 contexts; a full page may
            # hide further failures. Refuse rather than assume it is complete.
            if len(checks) >= 100:
                raise RuntimeError(
                    "too many check contexts to verify without pagination"
                )
            seen = set()
            pending = False
            for check in checks:
                kind = check["__typename"]
                if kind == "CheckRun":
                    seen.add(check["name"])
                    if check["status"] != "COMPLETED":
                        pending = True
                    elif check["conclusion"] != "SUCCESS":
                        raise RuntimeError(
                            f"check {check['name']} did not succeed: {check['conclusion']}"
                        )
                elif kind == "StatusContext":
                    if check["state"] in ("EXPECTED", "PENDING"):
                        pending = True
                    elif check["state"] != "SUCCESS":
                        raise RuntimeError(
                            f"check {check['context']} did not succeed: {check['state']}"
                        )
                else:
                    raise RuntimeError(f"unknown check type: {kind}")
            if not pending and EXPECTED_CHECKS <= seen:
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "timed out waiting for checks to register and succeed"
                )
            time.sleep(10)

    def merge(self, number, head, base):
        pr = json.loads(
            self.gh(
                "pr",
                "view",
                str(number),
                "--repo",
                REPO,
                "--json",
                "state,isDraft,baseRefName,headRefName,headRefOid,isCrossRepository,headRepository,headRepositoryOwner",
            )
        )
        if (
            pr["state"] != "OPEN"
            or pr["isDraft"]
            or pr["baseRefName"] != "dev"
            or pr["headRefName"] != PREFIX + self.upstream[:12]
            or pr["headRefOid"] != head
            or pr["isCrossRepository"]
            or (
                pr["headRepositoryOwner"]["login"] + "/" + pr["headRepository"]["name"]
            ).lower()
            != REPO.lower()
        ):
            raise RuntimeError("PR identity or head changed; resolve manually")
        self.wait_checks(number, head, base)
        self.confirm_base(base)
        # The REST endpoint does not silently enable auto-merge or enqueue a PR.
        merged = json.loads(
            self.gh(
                "api",
                "--method",
                "PUT",
                f"repos/{REPO}/pulls/{number}/merge",
                "-f",
                f"sha={head}",
                "-f",
                "merge_method=merge",
            )
        )
        if not merged.get("merged"):
            raise RuntimeError("GitHub did not merge the PR")
        pr = json.loads(
            self.gh(
                "pr", "view", str(number), "--repo", REPO, "--json", "state,mergeCommit"
            )
        )
        commit = (pr.get("mergeCommit") or {}).get("oid", "")
        if (
            pr["state"] != "MERGED"
            or not SHA.fullmatch(commit)
            or merged.get("sha") != commit
        ):
            raise RuntimeError("PR not confirmed merged; do not deploy")
        return commit
