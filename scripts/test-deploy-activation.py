#!/usr/bin/env python3
"""Run the remote activation script without Docker or production files."""

import unittest

if __package__:
    from .activation_cases_one import ActivationCasesOne
    from .activation_cases_two import ActivationCasesTwo
    from .activation_test_support import ActivationSupport
else:
    from activation_cases_one import ActivationCasesOne
    from activation_cases_two import ActivationCasesTwo
    from activation_test_support import ActivationSupport


class RemoteActivationTests(ActivationCasesOne, ActivationCasesTwo, ActivationSupport):
    def test_online_snapshot_required_before_stop(self):
        result, events, _, _, _ = self.run_activation(online_check=1)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(map(self.is_stop, events)))

    def test_online_archives_only_small_state(self):
        result, events, _, _, _ = self.run_activation(online_check=0)
        self.assertEqual(result.returncode, 0, result.stderr)
        archives = [event for event in events if self.is_archive(event, "c")]
        self.assertEqual(len(archives), 1)
        self.assertIn("auth.key", archives[0])
        self.assertIn("encryption.key", archives[0])
        self.assertNotIn(".", archives[0])
        self.assertTrue(any(map(self.is_up, events)))

    def test_online_archive_failure_recovers_old_service(self):
        result, events, compose, old, state = self.run_activation(
            online_check=0, fail_backup=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(map(self.is_up, events)))
        self.assertEqual(compose, old)
        self.assertEqual(state, "start")


if __name__ == "__main__":
    unittest.main()
