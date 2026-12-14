# Hostinger Release

`scripts/deploy.sh [branch]`（默认 `dev`）；完整流程另见脚本注释与部署前检查。

## 不可反推约束

- GitHub merge API 不能原子 pin base，合并前避免并发 merge；以 pinned commit 的 `git archive` 构建，只有 pushed commit 能进镜像。
- 本地 unix docker endpoint 构建；上传前本地 verify previous image。
- 切换前守卫必须全部满足：远端 image ID 与本地一致、旧容器仍在运行、旧 image 未被覆盖、mount 与 volume 从运行中的容器读取、备份不在 tmpfs、free space > 2×data。
- 切换序列：按下述路径预检 → stop 旧容器（30 秒宽限）→ 确认无应用 writer → 归档 → compose 旁置/重指 image → `up --no-build --pull never` → 每秒检查本地就绪，再检查公网版本。
- 镜像版本必须是 `branch-shortsha`；切换成功后无自动回滚（DB 可能已迁移），单实例窗口非零停机。
- optional rehearsal 不替代 pre-switch 备份。

## 首次采集分库升级

- 旧镜像没有 `io.gpt-load.capture-storage=separate` 时使用默认 `scripts/deploy.sh dev`。仅支持标准命名卷、`DATA_DIR=/app/data` 和空的 `DATABASE_DSN`；自定义路径、online 或 Litestream fast 会在停机前被拒绝。已分库的镜像不重复搬迁。
- 全卷归档校验后，新镜像以独立容器在原卷执行 `migrate-capture-db`，成功才切换 Compose。迁移开始即可能改动主库，失败保持停服；保留输出的 `pre-upgrade.*/data.tar`，确认无写入者后用同一镜像、卷和容器内路径离线续迁。不要直接启动旧版或重新运行要求旧容器在运行的发布脚本。回退需先恢复完整归档及原 Compose。

## 日常发布与定时在线备份（无 sidecar）

- 比较运行镜像提交到最终发布提交的全部变化。UI、协议和普通逻辑变更且确认持久化兼容，用 `DEPLOY_BACKUP_MODE=online scripts/deploy.sh dev`。涉及迁移、Schema、密钥或持久化格式变化，以及不确定时，用默认 `scripts/deploy.sh dev`，停写后归档整个 data。分步发布在 `--activate-only <完整 SHA>` 时指定模式。
- 首次或更新：将仓库 `scripts/online-backup.py` 放入主机 `/opt/gpt-load/scripts/`，将 `scripts/gpt-load-backup.{service,timer}` 放入 `/etc/systemd/system/`，执行 `systemctl daemon-reload`。首次需运行带快照接口的版本（旧版本无可用快照则按全量路径升级），再 `systemctl start gpt-load-backup.service`，成功后 `systemctl enable --now gpt-load-backup.timer`。每日北京时间 03:00 由网关在进程内执行 `VACUUM INTO`，经同盘移动生成一致副本，完整性检查通过才轮换，保留最近一份。手动补备同首次启动 service；失败查 `journalctl -u gpt-load-backup`。
- 禁止宿主机 SQLite 客户端打开运行中的主库，包括只读预检。曾在只读访问后出现网关 WAL 索引 SIGBUS。宿主机只对独立副本执行数据库检查，预检仅使用文件元数据、密钥及成功记录。
- online 在停机前检查同库、同密钥且 24 小时内成功的快照，不满足则退出，补备后重试。停机只归档小型状态，继续使用原卷。此模式接受恢复到快照时点，之后的写入若恢复将丢失；同盘备份不防整盘损坏。需精确停写点则使用全量。
- 恢复用 `/opt/gpt-load/online-backups/CURRENT/` 的 `snapshot.db`（目标名 `gpt-load.db`）及同份密钥；暂停定时器并确认无运行备份，按 sqlite-maintenance.md 在空卷中恢复，不混用旧 WAL/SHM，核对文件属主与权限，验证后再恢复定时器。

## Litestream 快速交接（预检后才允许）

默认仍走全量 tar 备份。只有 `DEPLOY_LITESTREAM_MODE=fast` 且 sidecar 预检全部通过才启用快速路径：

- 预检实际数据卷、sidecar 同卷；writer 列表使用 `docker ps -q --no-trunc` 的完整容器 ID，停写前允许旧容器（按容器 ID 识别）和 sidecar，停写后只允许 sidecar；未知 writer 在停写前拒绝。预检还包括 Litestream v0.5.18、可复用控制 socket（0600）、实际 DB 路径、配置 DB/socket 路径、复制后端认证/可恢复性；任何失败在停写前退出。
- 非数据库状态只归档必要文件（如 `auth.key`、`encryption.key`），不归档整个 data 目录或 `.db-litestream` sidecar 工作目录；SQLite/WAL/SHM 绝不热拷。`sync -wait -json` 后要求十进制 `txid > 0` 且 `replica_txid >= txid`。
- 恢复点保存十进制与 16 位十六进制 TXID。`restore -config <同一实际配置> -txid <hex> -dry-run -json` 必须返回 `max_txid == <hex>`，否则停止；这覆盖 S3/compaction 的最近保留窗口。恢复命令必须指定保存的 hex TXID，不用 `latest`。
- sidecar 部署使用 `scripts/compose.litestream.yml` + `scripts/litestream.yml`；对象存储凭据只通过 sidecar env file 的 `LITESTREAM_ACCESS_KEY_ID`/`LITESTREAM_SECRET_ACCESS_KEY` 注入，不写入配置或日志。
- 切换只 recreate gpt-load（`up --no-deps ... gpt-load`），Litestream sidecar 继续运行。应用在数据库迁移、运行时加载及日志服务启动后才开始响应 HTTP；每秒直接检查 `/health` 的状态与目标版本，不等待 Docker 的 Health 周期。发布演练另用普通请求和 SSE 证明业务就绪；公网 `/health` 仍按原入口校验。隔离演练可使用 `DEPLOY_REMOTE_ROOT`、`DEPLOY_REMOTE_COMPOSE_PROJECT`、`DEPLOY_REMOTE_APP_CONTAINER`、`DEPLOY_REMOTE_HEALTH_URL`。
- 任一同步/恢复点预检失败且 `switched=false` 时，trap 恢复尚未迁移的旧容器；`stop` 命令一发起即设置恢复标志，避免 stop 失败但容器已停止时漏恢复；切换后失败不自动回滚。

## 边界

GoDoxy ingress 切换与回滚观测、Caddy 移除历史见迁移归档（`.tmp/l5-doc-governance-migration/docs/root/godoxy-ingress.md`），仅作历史证据。
