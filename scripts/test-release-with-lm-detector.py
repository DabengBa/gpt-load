#!/usr/bin/env python3
"""Release orchestration tests; no GitHub, deployment, or network access."""

import importlib.util
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, call, patch

if __package__:
    from .release_local_git_test import LocalGitTest as LocalGitTest
else:
    from release_local_git_test import LocalGitTest as LocalGitTest

spec = importlib.util.spec_from_file_location(
    "release_with_lm_detector", Path(__file__).with_name("release-with-lm-detector.py")
)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseTest(unittest.TestCase):
    def backend(self, changed=True):
        backend = Mock()
        backend.base.return_value = "a" * 40
        backend.update.return_value = changed
        backend.open_pr.return_value = (42, "b" * 40)
        backend.merge.return_value = "c" * 40
        return backend

    def test_unchanged_deploys_exact_checked_commit(self):
        backend = self.backend(False)
        release.run_release(backend, "all", None)
        self.assertEqual(
            backend.mock_calls,
            [
                call.base(),
                call.update(),
                call.confirm_base("a" * 40),
                call.deploy("a" * 40, "all", None),
            ],
        )

    def test_changed_validates_creates_merges_verifies_then_deploys(self):
        backend = self.backend()
        release.run_release(backend, "--prepare-only", None)
        self.assertEqual(
            backend.mock_calls,
            [
                call.base(),
                call.update(),
                call.validate(),
                call.confirm_base("a" * 40),
                call.open_pr("a" * 40),
                call.merge(42, "b" * 40, "a" * 40),
                call.confirm_merged("c" * 40, "a" * 40, "b" * 40),
                call.confirm_base("c" * 40),
                call.deploy("c" * 40, "--prepare-only", None),
            ],
        )

    def test_failure_never_deploys(self):
        for step in (
            "base",
            "update",
            "validate",
            "confirm_base",
            "open_pr",
            "merge",
            "confirm_merged",
        ):
            with self.subTest(step=step):
                backend = self.backend()
                getattr(backend, step).side_effect = RuntimeError(step)
                with self.assertRaises(RuntimeError):
                    release.run_release(backend, "all", None)
                backend.deploy.assert_not_called()

    def test_activate_rejects_different_commit_before_deploy(self):
        backend = self.backend(False)
        with self.assertRaisesRegex(RuntimeError, "commit"):
            release.run_release(backend, "--activate-only", "d" * 40)
        backend.deploy.assert_not_called()

    def test_activate_with_upstream_changes_does_not_create_pr(self):
        backend = self.backend()
        with self.assertRaisesRegex(RuntimeError, "prepare"):
            release.run_release(backend, "--activate-only", "a" * 40)
        backend.open_pr.assert_not_called()
        backend.deploy.assert_not_called()


class BackendTest(unittest.TestCase):
    def setUp(self):
        self.backend = release.Backend("/tmp/release-test")
        self.backend.upstream = "d" * 40
        self.base = "a" * 40
        self.head = "b" * 40
        self.commit = "c" * 40

    def test_existing_pr_head_lookup_retains_missing_and_wrong_type_errors(self):
        for prs, error in (
            ([{"number": 1}], RuntimeError),
            ([{"number": 1, "head": None}], AttributeError),
            ([{"number": 1, "head": None}, {"number": 2}], RuntimeError),
        ):
            with self.subTest(prs=prs):
                self.backend.update_prs = Mock(return_value=prs)
                with self.assertRaises(error):
                    self.backend.open_pr(self.base)

    def test_merge_uses_real_gh_fields_and_confirms_repo_and_head(self):
        pr = {
            "state": "OPEN",
            "isDraft": False,
            "baseRefName": "dev",
            "headRefName": release.PREFIX + "d" * 12,
            "headRefOid": self.head,
            "isCrossRepository": False,
            "headRepository": {"name": "gpt-load"},
            "headRepositoryOwner": {"login": "DabengBa"},
        }
        self.backend.gh = Mock(
            side_effect=[
                json.dumps(pr),
                json.dumps({"merged": True, "sha": self.commit}),
                json.dumps({"state": "MERGED", "mergeCommit": {"oid": self.commit}}),
            ]
        )
        self.backend.wait_checks = Mock()
        self.backend.confirm_base = Mock()
        self.assertEqual(self.backend.merge(42, self.head, self.base), self.commit)
        self.backend.wait_checks.assert_called_once_with(42, self.head, self.base)
        api = self.backend.gh.call_args_list[1].args
        self.assertIn("sha=" + self.head, api)
        self.assertIn("merge_method=merge", api)

    def test_failed_checks_do_not_merge(self):
        pr = {
            "state": "OPEN",
            "isDraft": False,
            "baseRefName": "dev",
            "headRefName": release.PREFIX + "d" * 12,
            "headRefOid": self.head,
            "isCrossRepository": False,
            "headRepository": {"name": "gpt-load"},
            "headRepositoryOwner": {"login": "DabengBa"},
        }
        self.backend.gh = Mock(return_value=json.dumps(pr))
        self.backend.wait_checks = Mock(side_effect=RuntimeError("failed checks"))
        with self.assertRaises(RuntimeError):
            self.backend.merge(42, self.head, self.base)
        self.assertEqual(self.backend.gh.call_count, 1)

    def test_existing_pr_and_auth_failure_stop_before_push(self):
        for result in ([{"number": 1}], RuntimeError("authentication failed")):
            with self.subTest(result=result):
                self.backend.update_prs = Mock(
                    side_effect=result if isinstance(result, Exception) else None,
                    return_value=result,
                )
                self.backend.run = Mock()
                with self.assertRaises(RuntimeError):
                    self.backend.open_pr(self.base)
                self.backend.run.assert_not_called()

    def test_checks_wait_for_registration_and_pending_then_require_success(self):
        def status(items):
            return json.dumps(
                {
                    "headRefOid": self.head,
                    "baseRefOid": self.base,
                    "statusCheckRollup": items,
                }
            )

        def check(state, conclusion):
            return {
                "__typename": "CheckRun",
                "name": "deployment-tests",
                "status": state,
                "conclusion": conclusion,
            }

        self.backend.gh = Mock(
            side_effect=[
                status([]),
                status([check("IN_PROGRESS", "")]),
                status([check("COMPLETED", "SUCCESS")]),
            ]
        )
        with patch.object(release.time, "sleep") as sleep:
            self.backend.wait_checks(42, self.head, self.base)
        self.assertEqual(sleep.call_count, 2)

    def test_cancelled_and_other_non_success_checks_never_pass(self):
        for conclusion in ("CANCELLED", "FAILURE", "SKIPPED", "NEUTRAL", "TIMED_OUT"):
            with self.subTest(conclusion=conclusion):
                self.backend.gh = Mock(
                    return_value=json.dumps(
                        {
                            "headRefOid": self.head,
                            "baseRefOid": self.base,
                            "statusCheckRollup": [
                                {
                                    "__typename": "CheckRun",
                                    "name": "deployment-tests",
                                    "status": "COMPLETED",
                                    "conclusion": conclusion,
                                }
                            ],
                        }
                    )
                )
                with self.assertRaisesRegex(RuntimeError, "check"):
                    self.backend.wait_checks(42, self.head, self.base)

    def test_missing_checks_timeout_and_auth_errors_fail_closed(self):
        response = json.dumps(
            {"headRefOid": self.head, "baseRefOid": self.base, "statusCheckRollup": []}
        )
        self.backend.gh = Mock(return_value=response)
        with (
            patch.object(release.time, "monotonic", side_effect=[0, 1801]),
            patch.object(release.time, "sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self.backend.wait_checks(42, self.head, self.base)
        self.backend.gh = Mock(side_effect=subprocess.CalledProcessError(1, "gh"))
        with self.assertRaises(subprocess.CalledProcessError):
            self.backend.wait_checks(42, self.head, self.base)

    def test_status_context_cannot_replace_expected_actions_job(self):
        response = {
            "headRefOid": self.head,
            "baseRefOid": self.base,
            "statusCheckRollup": [
                {
                    "__typename": "StatusContext",
                    "context": "deployment-tests",
                    "state": "SUCCESS",
                }
            ],
        }
        self.backend.gh = Mock(return_value=json.dumps(response))
        with (
            patch.object(release.time, "monotonic", side_effect=[0, 1801]),
            patch.object(release.time, "sleep"),
        ):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self.backend.wait_checks(42, self.head, self.base)

    def test_checks_ref_changes_and_additional_failure_stop(self):
        success = {
            "__typename": "CheckRun",
            "name": "deployment-tests",
            "status": "COMPLETED",
            "conclusion": "SUCCESS",
        }
        cases = {
            "head": {"headRefOid": "f" * 40},
            "base": {"baseRefOid": "f" * 40},
            "failure": {
                "statusCheckRollup": [
                    success,
                    {
                        "__typename": "StatusContext",
                        "context": "other",
                        "state": "FAILURE",
                    },
                ]
            },
            "full page": {"statusCheckRollup": [success] * 100},
        }
        for name, changes in cases.items():
            with self.subTest(case=name):
                response = {
                    "headRefOid": self.head,
                    "baseRefOid": self.base,
                    "statusCheckRollup": [success],
                }
                response.update(changes)
                self.backend.gh = Mock(return_value=json.dumps(response))
                with self.assertRaises(RuntimeError):
                    self.backend.wait_checks(42, self.head, self.base)

    @patch.object(release.subprocess, "run")
    def test_branch_create_is_atomic_even_if_another_writer_races(self, subprocess_run):
        subprocess_run.return_value.returncode = 2
        self.backend.update_prs = Mock(
            side_effect=[
                [],
                [{"head": {"ref": release.PREFIX + "d" * 12}, "number": 42}],
            ]
        )
        self.backend.run = Mock()
        self.backend.git = Mock(return_value=self.head)
        self.backend.confirm_base = Mock()
        self.backend.open_pr(self.base)
        push = next(
            c.args
            for c in self.backend.run.call_args_list
            if c.args[:2] == ("git", "push")
        )
        self.assertIn(
            "--force-with-lease=refs/heads/" + release.PREFIX + "d" * 12 + ":", push
        )

    def test_changed_merge_base_never_passes_verification(self):
        self.backend.remote_dev = Mock(return_value=self.commit)
        self.backend.git = Mock(return_value="e" * 40 + " " + self.head)
        with self.assertRaisesRegex(RuntimeError, "different base"):
            self.backend.confirm_merged(self.commit, self.base, self.head)


if __name__ == "__main__":
    unittest.main()
