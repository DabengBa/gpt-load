# 清理升级前的 Debug Capture

凭据脱敏仅适用于新写入的 Capture，不追溯改写历史记录。从旧主库升级时，先按 [升级说明](../../README_CN.md) 完成采集库迁移。复制过来的历史记录仍应视为敏感数据。

如需提前删除全部历史 Capture，请先停止应用，确认独立采集库 `${DATA_DIR}/capture.db` 的实际路径，然后仅对采集库执行：

```sh
sqlite3 /path/to/capture.db <<'SQL'
PRAGMA foreign_keys=ON;
BEGIN IMMEDIATE;
DELETE FROM debug_capture_chunks;
DELETE FROM debug_capture_attempts;
DELETE FROM debug_captures;
COMMIT;
SQL
```

然后重新启动应用。这只删除当前数据库中的 Capture 行，不删除普通请求日志或配额；旧备份、已导出的 ZIP、数据库空闲页或日志文件不会因此成为脱敏副本，应按其原有敏感资料方式管理。
