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
    def test_legacy_migrates_after_verified_backup_before_switch(self):
        result, events, _, _, _ = self.run_activation(legacy=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        migrations = [e for e in events if "migrate-capture-db" in e]
        self.assertEqual(len(migrations), 1)
        cmd = migrations[0]
        self.assertEqual(cmd[:2], ["docker", "run"])
        self.assertIn(
            "type=volume,src=gpt-load_gpt-load-data-ac7ddfe3,dst=/app/data", cmd
        )
        self.assertEqual(
            cmd[-6:],
            [
                "sha256:" + "c" * 64,
                "migrate-capture-db",
                "--source",
                "/app/data/gpt-load.db",
                "--target",
                "/app/data/capture.db",
            ],
        )
        self.assertLess(
            self.event_index(events, lambda e: self.is_archive(e, "t"), "tar"),
            events.index(cmd),
        )
        self.assertLess(
            events.index(cmd), self.event_index(events, self.is_switch, "switch")
        )

    def test_legacy_migration_failure_keeps_backup_and_service_stopped(self):
        result, events, compose, old, state = self.run_activation(
            legacy=True, fail_migration=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pre-upgrade.", result.stderr)
        self.assertEqual((compose, state), (old, "stop"))
        self.assertFalse(any(map(self.is_up, events)))

    def test_legacy_requires_full_backup_and_default_paths_before_stop(self):
        for options in [
            {"online_check": 0},
            {"fast_mode": True},
            {"app_dsn": "DATABASE_DSN=file:/other.db"},
        ]:
            with self.subTest(options=options):
                result, events, _, _, _ = self.run_activation(legacy=True, **options)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(map(self.is_stop, events)))

    def test_split_image_does_not_repeat_migration(self):
        result, events, _, _, _ = self.run_activation()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(any("migrate-capture-db" in e for e in events))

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
