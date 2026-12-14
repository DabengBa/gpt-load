set -euo pipefail
compose_project=${DEPLOY_REMOTE_COMPOSE_PROJECT:-gpt-load}
app_container=${DEPLOY_REMOTE_APP_CONTAINER:-gpt-load}
app_service=gpt-load
health_url=${DEPLOY_REMOTE_HEALTH_URL:-http://127.0.0.1:3001}
tag=$1
image_id=$2
previous=$3
version=$4
fast_mode=$5
litestream_timeout=$6
litestream_config=$7
litestream_db=$8
litestream_socket=$9
litestream_container=${10}
litestream_replica_dir=${11}
trap '' HUP
umask 077
remote_root=${DEPLOY_REMOTE_ROOT:-/opt/gpt-load}
cd "$remote_root"
compose=docker-compose.yml
exec 9>.sqlite-backup.lock
flock -n 9 || { echo '在线备份或发布正在进行' >&2; exit 1; }
case "$fast_mode" in
  online)
    [ "$app_container" = gpt-load ] || exit 1
    DEPLOY_LOCK_FD=9 python3 scripts/online-backup.py --deploy-check
    ;;
  ''|fast) ;;
  *) echo '未知备份模式' >&2; exit 2 ;;
esac
docker image inspect "$tag" >/dev/null
# 服务器上的镜像必须就是本地验证过的那一个，避免上传被替换或截断。
[ "$(docker image inspect "$tag" --format '{{.Id}}')" = "$image_id" ] || {
  echo '服务器镜像 ID 与本地验证的镜像不一致，拒绝切换' >&2; exit 1
}
[ "$(docker inspect "$app_container" --format '{{.State.Running}}')" = true ] || {
  echo '发布必须从运行中的旧容器开始，禁止预先手工停机' >&2; exit 1
}
# 升级验证基于旧镜像的数据库；停机前确认生产仍是该镜像，否则结论不再适用。
[ "$(docker inspect "$app_container" --format '{{.Image}}')" = "$previous" ] || {
  echo '生产旧镜像在验证后被替换，拒绝切换；请重新执行发布' >&2; exit 1
}
old=$(sed -n 's/^    image: gpt-load:\(.*\)$/\1/p' "$compose" | head -1)
[ -n "$old" ] || { echo '未找到现有 gpt-load 镜像配置' >&2; exit 1; }
# 数据卷名由运行中的容器决定，不硬编码。
data=$(docker inspect "$app_container" --format '{{range .Mounts}}{{if eq .Destination "/app/data"}}{{.Source}}{{end}}{{end}}')
volume=$(docker inspect "$app_container" --format '{{range .Mounts}}{{if eq .Destination "/app/data"}}{{.Name}}{{end}}{{end}}')
[ -n "$data" ] && [ -n "$volume" ] || { echo '未找到运行容器的数据挂载' >&2; exit 1; }
capture_storage=$(docker image inspect "$previous" --format '{{with .Config.Labels}}{{index . "io.gpt-load.capture-storage"}}{{end}}')
if [ "$capture_storage" != separate ]; then
  [ -z "$fast_mode" ] || { echo '首次采集分库升级必须使用默认全量备份' >&2; exit 1; }
  app_env=$(docker inspect "$app_container" --format '{{range .Config.Env}}{{println .}}{{end}}')
  if grep -qE '^DATABASE_DSN=.+$' <<< "$app_env" || ! grep -qx 'DATA_DIR=/app/data' <<< "$app_env"; then
    echo '自动采集迁移要求 DATA_DIR=/app/data 且不设置自定义 DATABASE_DSN' >&2; exit 1
  fi
fi
size=$(du -sb "$data" | cut -f1)
avail=$(df -B1 --output=avail "$PWD" | tail -n 1)
[ "$avail" -gt "$((size * 2))" ] || { echo '最终备份空间不足' >&2; exit 1; }
# 同盘备份不能落在内存盘上，否则既不是恢复点也可能耗尽内存。
filesystem=$(findmnt -n -o FSTYPE -T "$PWD")
case "$filesystem" in
  tmpfs|ramfs) echo "备份目录位于 $filesystem，不能作为恢复点" >&2; exit 1 ;;
esac
backup=$(mktemp -d "$PWD/pre-upgrade.XXXXXXXX")
cp -- "$compose" "$backup/docker-compose.yml"
fast_restore_txid=
fast_restore_record="$backup/litestream-restore-point.json"
stop_invoked=false
switched=false
recover_before_switch() {
  result=$?
  if [ "$stop_invoked" = true ] && [ "$switched" = false ]; then
    echo '切换前失败，源库未修改，立即恢复旧容器' >&2
    cp -- "$backup/docker-compose.yml" "$compose" || true
    docker start "$app_container" || true
  fi
  exit "$result"
}
trap recover_before_switch EXIT

# 快速路径的全部预检在停写之前完成；任何一项不满足都在不触碰源库的情况下恢复旧实例。
if [ "$fast_mode" = fast ]; then
  # 快速路径只接受预检通过的 Litestream 侧车；任何不满足都退回尚未迁移的旧路径。
  [ -n "$litestream_timeout" ] || { echo 'Litestream 同步超时未配置' >&2; exit 1; }
  sidecar=$litestream_container
  [ "$(docker inspect "$sidecar" --format '{{.State.Running}}')" = true ] || {
    echo 'Litestream 侧车未运行，拒绝快速路径并恢复旧实例' >&2; exit 1
  }
  sidecar_id=$(docker inspect "$sidecar" --format '{{.Id}}')
  [ -n "$sidecar_id" ] || { echo '无法确定 Litestream 侧车 ID' >&2; exit 1; }
  sidecar_mount=$(docker inspect "$sidecar" --format \
    '{{range .Mounts}}{{if eq .Destination "/app/data"}}{{.Name}}{{end}}{{end}}')
  [ "$sidecar_mount" = "$volume" ] || {
    echo "Litestream 侧车与 gpt-load 不在同一挂载: $sidecar_mount != $volume" >&2; exit 1
  }
  docker_ps=$(docker ps -q --no-trunc --filter volume="$volume") || {
    echo '无法确认数据卷写入者，拒绝快速路径' >&2; exit 1
  }
  printf '%s' "$docker_ps" > "$backup/fast-pre-stop-writers.txt"
  old_id=$(docker inspect "$app_container" --format '{{.Id}}')
  while IFS= read -r writer_id; do
    [ -n "$writer_id" ] || continue
    case "$writer_id" in
      "$sidecar_id"|"$old_id") continue ;;
      *) { echo '数据卷仍有 Litestream 侧车和旧容器之外的写入者' >&2; exit 1; } ;;
    esac
  done <<EOF
$docker_ps
EOF
  # 数据库路径必须来自运行中的容器；自定义 DATABASE_DSN 不能静默通过预检。
  app_env=$(docker inspect "$app_container" --format '{{range .Config.Env}}{{println .}}{{end}}')
  if grep -qE '^DATABASE_DSN=.+$' <<< "$app_env" || ! grep -qx 'DATA_DIR=/app/data' <<< "$app_env"; then
    echo '快速路径要求 DATA_DIR=/app/data 且不设置自定义 DATABASE_DSN' >&2; exit 1
  fi
  # 侧车内 litestream 命令由镜像提供；版本与配置均从同一 sidecar 读取。
  sidecar_litestream=$(docker exec "$sidecar" sh -c 'command -v litestream')
  [ -n "$sidecar_litestream" ] || { echo '侧车内没有 litestream 命令' >&2; exit 1; }
  sidecar_version=$(docker exec "$sidecar" "$sidecar_litestream" version | head -1)
  [ "$sidecar_version" = v0.5.18 ] || {
    echo "侧车 Litestream 版本必须预检为 v0.5.18，实际为 $sidecar_version" >&2; exit 1
  }
  db=$litestream_db
  [ "$db" = /app/data/gpt-load.db ] || {
    echo "Litestream 数据库路径不是实际 gpt-load 数据库: $db" >&2; exit 1
  }
  [ -f "$data/gpt-load.db" ] || { echo "Litestream 数据库不存在: $db" >&2; exit 1; }
  socket=$litestream_socket

  # 实际配置路径由运行中 sidecar 的 command 决定，不可与脚本参数各说各话。
  config=$litestream_config
  sidecar_config=$(docker inspect "$sidecar" --format '{{range .Config.Cmd}}{{println .}}{{end}}' |
    awk '/^(-config|--config)$/ { getline; print; exit }')
  [ -n "$sidecar_config" ] || { echo '无法从侧车读取实际 Litestream 配置参数' >&2; exit 1; }
  [ "$sidecar_config" = "$config" ] || {
    echo "Litestream 脚本配置与侧车实际配置不一致: $config != $sidecar_config" >&2; exit 1
  }
  echo "Litestream 使用同一配置: $config"
  docker exec "$sidecar" sh -c 'test -S "$1" && [ "$(stat -c %a "$1")" = 600 ] && grep -Fxq "  path: $1" "$2"' sh "$socket" "$config" || {
    echo "Litestream 侧车内控制 socket 不可复用: $socket" >&2; exit 1
  }
  replica_dir=$litestream_replica_dir
  expected_replica=file
  [ -n "$replica_dir" ] || expected_replica=s3
  docker exec "$sidecar" sh -c 'test -r "$1"' sh "$db" || {
    echo 'Litestream 侧车无法读取实际数据库' >&2; exit 1
  }
  active_replica=$(docker exec "$sidecar" "$sidecar_litestream" restore \
    -config "$config" -dry-run -json "$db") || {
    echo 'Litestream 实际配置的数据库路径或复制路径不可恢复' >&2; exit 1
  }
  grep -Eq "\"replica\"[[:space:]]*:[[:space:]]*\"$expected_replica\"" <<< "$active_replica" || {
    echo "Litestream 实际副本类型不是 $expected_replica" >&2; exit 1
  }
fi

echo "停写并备份: $backup"
stop_invoked=true
docker compose -p "$compose_project" -f "$compose" stop -t 30 "$app_service"
[ "$(docker inspect "$app_container" --format '{{.State.Running}}')" = false ]
if [ "$fast_mode" != fast ]; then
  # 默认全量 tar 要求卷上没有任何运行中的容器，docker ps 失败必须 fail closed。
  docker_ps=$(docker ps -q --no-trunc --filter volume="$volume") || {
    echo '无法确认数据卷写入者，拒绝备份' >&2; exit 1
  }
  [ -z "$docker_ps" ] || {
    echo '数据卷仍有运行中的容器写入者' >&2; exit 1
  }
  if [ "$fast_mode" = online ]; then
    state_files=(auth.key encryption.key)
    if [ -f "$data/runtime-state.checkpoint.json" ]; then state_files+=(runtime-state.checkpoint.json); fi
    tar -C "$data" -cf "$backup/non-db-state.tar" "${state_files[@]}"
    tar -tf "$backup/non-db-state.tar" >/dev/null
  else
    tar -C "$data" -cf "$backup/data.tar" .
    tar -tf "$backup/data.tar" >/dev/null
  fi
else
  docker_ps=$(docker ps -q --no-trunc --filter volume="$volume") || {
    echo '无法确认数据卷写入者，拒绝快速路径' >&2; exit 1
  }
  printf '%s' "$docker_ps" > "$backup/fast-post-stop-writers.txt"
  while IFS= read -r writer_id; do
    [ -n "$writer_id" ] || continue
    [ "$writer_id" = "$sidecar_id" ] || {
      echo '数据卷仍有 Litestream 侧车之外的写入者' >&2; exit 1
    }
  done <<EOF
$docker_ps
EOF
  # 非数据库状态单独归档；SQLite 及其 WAL/SHM 绝不热拷。
  # 只包含非 DB 必要状态；不归档整个 data 目录，避免 Litestream sidecar 工作目录与临时文件。
  state_files=()
  for file in auth.key encryption.key runtime-state.checkpoint.json; do
    [ ! -f "$data/$file" ] || state_files+=("$file")
  done
  tar -C "$data" -cf "$backup/non-db-state.tar" --files-from=/dev/null "${state_files[@]}"
  tar -tf "$backup/non-db-state.tar" >/dev/null
  sync_json=$(docker exec "$sidecar" "$sidecar_litestream" sync \
    -socket "$socket" -wait -timeout "$litestream_timeout" -json "$db") || {
    echo 'Litestream 同步失败，已恢复未迁移的旧实例' >&2; exit 1
  }
  echo "$sync_json" > "$backup/litestream-sync.json"
  txid=$(printf '%s' "$sync_json" | grep -E '"txid"[[:space:]]*:' | tail -1 | grep -oE '[0-9]+')
  replica_txid=$(printf '%s' "$sync_json" | sed -n 's/.*"replica_txid"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' | tail -1)
  [ -n "$txid" ] && [ "$txid" -gt 0 ] || { echo "Litestream 同步未返回有效十进制 TXID" >&2; exit 1; }
  [ -n "$replica_txid" ] && [ "$replica_txid" -ge "$txid" ] || {
    echo "Litestream replica_txid=$replica_txid 未覆盖本地 txid=$txid" >&2; exit 1
  }
  # restore -txid 接收十六进制；保存十进制供审计，恢复时使用精确 TXID 而非 latest。
  printf '%s' "$txid" > "$backup/litestream-txid.dec"
  printf '%016x' "$txid" > "$backup/litestream-txid.hex"
  restore_point="sidecar=$sidecar config=$config db=$db txid_dec=$txid replica_txid_dec=$replica_txid txid_hex=$(cat "$backup/litestream-txid.hex") replica=$expected_replica"
  printf '%s\n' "$restore_point" > "$fast_restore_record"
  # 预检精确 TXID 的恢复计划；若被压缩/保留策略清理则该计划失败，停止切换。
  plan=$(docker exec "$sidecar" "$sidecar_litestream" restore \
    -config "$config" -txid "$(cat "$backup/litestream-txid.hex")" \
    -dry-run -json "$db") || {
    echo 'Litestream 精确 TXID 恢复计划不可用，已恢复未迁移的旧实例' >&2; exit 1
  }
  echo "$plan" > "$backup/litestream-restore-plan.json"
  plan_txid=$(printf '%s' "$plan" | sed -n 's/.*"max_txid"[[:space:]]*:[[:space:]]*"\([0-9a-fA-F]*\)".*/\1/p' | tail -1)
  [ "${plan_txid,,}" = "$(cat "$backup/litestream-txid.hex")" ] || {
    echo "Litestream 恢复计划未覆盖精确 TXID: $plan_txid" >&2; exit 1
  }
  fast_restore_txid=$txid
  echo "Litestream 已验证恢复点: $restore_point"
fi
if [ "$capture_storage" != separate ]; then
  # 从此处起主库可能已变化，禁止 EXIT trap 自动重启旧服务。
  switched=true
  docker run --rm --pull never --network none \
    --mount "type=volume,src=$volume,dst=/app/data" "$image_id" \
    migrate-capture-db --source /app/data/gpt-load.db --target /app/data/capture.db || {
    echo "采集迁移失败，保持停服；使用同一镜像和路径离线续迁，或恢复完整备份：$backup" >&2
    exit 1
  }
fi
echo '最终备份完成，立即切换镜像'
cp -- "$compose" "$compose.bak-$(date +%Y%m%d%H%M%S)-$old"
sed -i "s|^    image: gpt-load:.*|    image: $tag|" "$compose"
sed -i "s|^    # 自建镜像:.*|    # 自建镜像:$tag，由本地 scripts/deploy.sh 构建并上传。|" "$compose"
switched=true
docker compose -p "$compose_project" -f "$compose" up -d --no-deps --no-build --pull never "$app_service"

version_ok=false
for _ in $(seq 1 360); do
  sleep 1
  health=$(curl -fsS --max-time 5 "$health_url/health" 2>/dev/null || true)
  if [[ "$health" == *'"status":"ok"'* && "$health" == *"\"version\":\"$version\""* ]]; then
    version_ok=true
    break
  fi
done
echo "目标版本就绪: $version_ok"
[ "$version_ok" = true ] || {
  echo "目标版本未就绪，最终备份: $backup；数据库可能已迁移，按 docs/deployment.md 排障与回滚" >&2
  exit 1
}

if [ "$fast_mode" = fast ]; then
  echo "Litestream 恢复点: $fast_restore_txid ($fast_restore_record)"
fi
