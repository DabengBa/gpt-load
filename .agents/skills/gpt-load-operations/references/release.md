# Hostinger Release

`scripts/deploy.sh [branch]`（默认 `dev`）；完整流程另见脚本注释与部署前检查。

## 不可反推约束

- GitHub merge API 不能原子 pin base，合并前避免并发 merge；以 pinned commit 的 `git archive` 构建，只有 pushed commit 能进镜像。
- 本地 unix docker endpoint 构建；上传前本地 verify previous image。
- 切换前守卫必须全部满足：远端 image ID 与本地一致、旧容器仍在运行、旧 image 未被覆盖、mount 与 volume 从运行中的容器读取、备份不在 tmpfs、free space > 2×data。
- 切换序列：stop 旧容器（30 秒宽限）→ 确认无 writer → `tar` 整个 data 目录 → compose 旁置/重指 image → `up --no-build --pull never` → 72×5s 本地健康 + 公网健康。
- 镜像版本必须是 `branch-shortsha`；切换成功后无自动回滚（DB 可能已迁移），单实例窗口非零停机。
- optional rehearsal 不替代 pre-switch 备份。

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
