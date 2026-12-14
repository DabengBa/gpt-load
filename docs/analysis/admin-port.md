# 管理端口与运行指标部署说明

## 监听与发布范围

- `HOST`/`PORT` 保持现有数据端口。`ADMIN_PORT=0`（默认）与单端口模式一致，所有路由仍由同一监听器提供。
- 启用独立管理端口时设置 `ADMIN_PORT`，`ADMIN_HOST` 默认 `127.0.0.1`。数据端口承载模型 API、模型列表、SSE、WebSocket；管理端口承载管理后台、配置、调度、Capture 与指标。两端都提供 `/health`。
- AccessKey 自助查询（`/api/auth/session`、`/api/home`、`/api/home/statistics`、`/api/models`、`/api/usage`、`/api/logs`、`/api/logs/:request_id`）保留在数据端口，仍受原有只读权限约束；管理操作与凭据查询不在数据端口开放。
- 容器内监听地址与宿主机发布范围是两个不同概念。容器内 `HOST`/`ADMIN_HOST` 决定进程绑定地址；Compose 的 `ports` 决定宿主机可访问范围。启用独立管理端口后，需显式发布该端口，并限制到 loopback 或受保护网段；不要让管理端口随数据端口一起对公网开放。

## 指标

- `METRICS_ENABLED=false` 为默认建议值。启用后 `/metrics` 通过管理访问控制，仅管理员可抓取；双端口模式下方可用独立管理地址，数据端口不提供该入口。

## 配额预占

- `ACCESS_QUOTA_RESERVE_OUTPUT_TOKENS=4096` 是首版建议的服务端输出 token 预占上限。未指定输出限制时按服务端预算估算；客户端 128K 输出限制不会冻结 128K，也不会改变真实生成上限。
