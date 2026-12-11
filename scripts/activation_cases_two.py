import os


class ActivationCasesTwo:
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
        result, events, _compose, _original, _ = self.run_activation(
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
        result, _events, compose, _, _ = self.run_activation(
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
