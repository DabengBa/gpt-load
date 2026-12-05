class ActivationCasesOne:
    def test_success_stops_and_validates_backup_before_switch(self):
        result, events, compose, _, _ = self.run_activation()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        precheck = self.event_index(
            events, lambda e: e[:3] == ["docker", "image", "inspect"], "image precheck"
        )
        space = self.event_index(events, lambda e: e[0] == "df", "free-space precheck")
        stop = self.event_index(events, self.is_stop, "old container stop")
        backup = self.event_index(
            events, lambda e: self.is_archive(e, "c"), "backup creation"
        )
        validate = self.event_index(
            events, lambda e: self.is_archive(e, "t"), "backup validation"
        )
        switch = self.event_index(events, self.is_switch, "compose image switch")
        up = self.event_index(events, self.is_up, "new container start")
        self.assertLess(precheck, stop)
        self.assertLess(space, stop)
        self.assertLess(stop, backup)
        self.assertLess(backup, validate)
        self.assertLess(validate, switch)
        self.assertLess(switch, up)
        self.assertIn("image: gpt-load:new", compose)
        self.assertFalse(any(e[:2] == ["docker", "start"] for e in events))
        self.assertTrue(
            any(
                e[:2] == ["docker", "ps"]
                and "volume=gpt-load_gpt-load-data-ac7ddfe3" in e
                for e in events
            ),
            events,
        )

    def test_backup_failure_restarts_old_without_switching(self):
        result, events, compose, original, state = self.run_activation(fail_backup=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("injected backup creation failure", result.stderr)
        stop = self.event_index(events, self.is_stop, "old container stop")
        backup = self.event_index(
            events, lambda e: self.is_archive(e, "c"), "failed backup"
        )
        restart = self.event_index(
            events,
            lambda e: e[:2] == ["docker", "start"] and "gpt-load" in e,
            "old container recovery",
        )
        self.assertLess(stop, backup)
        self.assertLess(backup, restart)
        self.assertEqual(state, "start")
        self.assertEqual(compose, original)
        self.assertFalse(any(self.is_switch(e) for e in events), events)
        self.assertFalse(any(self.is_up(e) for e in events), events)

    def test_stale_production_image_is_rejected_before_stopping(self):
        # 验证用的旧镜像已经被替换：升级结论失效，必须在停写前拒绝。
        result, events, compose, original, _ = self.run_activation(
            production_image="sha256:" + "d" * 64
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("生产旧镜像在验证后被替换", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_server_image_must_be_the_locally_verified_one(self):
        result, events, compose, original, _ = self.run_activation(
            image_id="sha256:" + "e" * 64
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("服务器镜像 ID 与本地验证的镜像不一致", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_backup_on_a_memory_filesystem_is_rejected_before_stopping(self):
        # 内存盘上的归档不是恢复点。
        result, events, compose, original, _ = self.run_activation(backup_fs="tmpfs")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("不能作为恢复点", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_healthy_container_running_the_wrong_version_fails(self):
        result, events, compose, _, _ = self.run_activation(
            served_version="dev-0000000"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("目标版本未就绪", result.stderr)
        self.assertIn("image: gpt-load:new", compose)

    def test_slow_startup_beyond_two_minutes_is_still_accepted(self):
        result, events, compose, _, _ = self.run_activation(
            health_sequence=",".join(["starting"] * 29 + ["healthy"])
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("image: gpt-load:new", compose)

    def test_never_healthy_container_still_fails(self):
        result, events, compose, _, _ = self.run_activation(
            served_version="dev-0000000"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("目标版本未就绪", result.stderr)

    def test_default_path_uses_full_tar_and_short_readiness_polling(self):
        result, events, compose, _, _ = self.run_activation(
            health_sequence=",".join(["starting"] * 5 + ["healthy"])
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(any(self.is_archive(event, "c") for event in events))
        self.assertFalse(any(event[0] == "litestream" for event in events))
        sleeps = [event for event in events if event[0] == "sleep"]
        self.assertTrue(sleeps)
        self.assertTrue(all(event[1:] == ["1"] for event in sleeps), sleeps)
        self.assertTrue(
            any(event[0] == "curl" and "/health" in " ".join(event) for event in events)
        )

    def test_fast_path_sync_failure_restarts_old_without_switching(self):
        result, events, compose, original, state = self.run_activation(
            fast_mode=True, fail_sync=True
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("同步失败", result.stderr)
        stop = self.event_index(events, self.is_stop, "old container stop")
        sync = self.event_index(
            events, lambda e: e[3:5] == ["litestream", "sync"], "litestream sync"
        )
        restart = self.event_index(
            events,
            lambda e: e[:2] == ["docker", "start"] and "gpt-load" in e,
            "old container recovery",
        )
        self.assertLess(stop, sync)
        self.assertLess(sync, restart)
        self.assertEqual(state, "start")
        self.assertEqual(compose, original)
        self.assertFalse(any(self.is_switch(e) for e in events), events)
        self.assertFalse(any(self.is_up(e) for e in events), events)
        self.assertFalse(
            any(
                self.is_archive(e, "c") and not any("non-db-state" in arg for arg in e)
                for e in events
            ),
            events,
        )
        nondb = next(
            e
            for e in events
            if self.is_archive(e, "c") and "non-db-state" in " ".join(e)
        )
        self.assertIn("auth.key", nondb)
        self.assertIn("encryption.key", nondb)
        self.assertNotIn(".", nondb[2:-2])

    def test_fast_path_rejects_replica_txid_behind_local_txid(self):
        result, events, compose, original, state = self.run_activation(
            fast_mode=True, txid="42", replica_txid="41"
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("replica_txid", result.stderr)
        self.event_index(
            events,
            lambda e: e[:2] == ["docker", "start"] and "gpt-load" in e,
            "old container recovery",
        )
        self.assertEqual(state, "start")
        self.assertEqual(compose, original)
        self.assertFalse(any(self.is_switch(e) for e in events), events)
        self.assertFalse(any(self.is_up(e) for e in events), events)

    def test_fast_path_success_orders_sync_before_switch_and_saves_restore_point(self):
        result, events, compose, _, state = self.run_activation(fast_mode=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        stop = self.event_index(events, self.is_stop, "old container stop")
        sync = self.event_index(
            events, lambda e: e[3:5] == ["litestream", "sync"], "litestream sync"
        )
        nondb = self.event_index(
            events, lambda e: self.is_archive(e, "c"), "non-DB state backup"
        )
        switch = self.event_index(events, self.is_switch, "compose image switch")
        up = self.event_index(events, self.is_up, "new container start")
        self.assertLess(stop, sync)
        self.assertLess(sync, switch)
        self.assertLess(switch, up)
        self.assertLess(nondb, switch)
        self.assertIn("image: gpt-load:new", compose)
        self.assertEqual(state, "running")
        self.assertFalse(
            any(e[:2] == ["docker", "compose"] and "restart" in e for e in events)
        )
        self.assertTrue(any(e[3:5] == ["litestream", "restore"] for e in events))
        self.assertTrue(
            any(event[0] == "curl" and "/health" in " ".join(event) for event in events)
        )
        self.assertTrue(
            all(event[1:] == ["1"] for event in events if event[0] == "sleep")
        )

    def test_fast_path_requires_running_preflighted_sidecar(self):
        result, events, compose, original, _ = self.run_activation(
            fast_mode=True, sidecar_ok=False
        )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("侧车", result.stderr)
        self.assertFalse(any(self.is_stop(e) for e in events), events)
        self.assertEqual(compose, original)

    def test_fast_path_accepts_old_container_as_only_pre_stop_writer(self):
        old_id = "old-container-id-full-000000000000"
        sidecar_id = "sidecar-container-id"
        result, events, compose, _, _ = self.run_activation(
            fast_mode=True,
            ps_containers=[old_id, sidecar_id],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(compose, "services:\n  gpt-load:\n    image: gpt-load:new\n")
        self.assertFalse(any(self.is_switch(e) for e in events[:2]))

    def test_fast_path_ignores_transient_container_health_status(self):
        result, events, compose, _, _ = self.run_activation(
            fast_mode=True,
            health_sequence=",".join(["starting"] * 5 + ["healthy"]),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(
            any(event[:3] == ["docker", "inspect", "gpt-load"] for event in events)
        )
        health_curls = [
            event
            for event in events
            if event[0] == "curl" and any("/health" in arg for arg in event)
        ]
        self.assertTrue(health_curls)
        sleeps = [event for event in events if event[0] == "sleep"]
        self.assertEqual(len(sleeps), 6)
        self.assertIn("image: gpt-load:new", compose)
