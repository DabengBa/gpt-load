#!/usr/bin/env bash
# 本地构建已推送提交，本地验证镜像，上传后停写备份并切换 Hostinger 服务。
# vps-kl 是 Hostinger 服务器。用法与回滚见 docs/deployment.md。
set -euo pipefail

branch=${1:-dev}
mode=${2:-all}
expected=${3:-}
case "$mode" in
  all|--prepare-only) [ "$#" -le 2 ] || { echo '参数过多' >&2; exit 2; } ;;
  --activate-only)
    [ "$#" -eq 3 ] && [[ "$expected" =~ ^[0-9a-f]{40}$ ]] || {
      echo '用法: scripts/deploy.sh <分支> --activate-only <已演练的完整提交SHA>' >&2; exit 2
    } ;;
  *) echo "未知发布模式: $mode" >&2; exit 2 ;;
esac
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[ "$branch" = dev ] || { echo '发布前同步仅支持 dev 分支，拒绝其他分支' >&2; exit 2; }

# 正常入口必须先通过同步门禁；门禁从固定提交导出脚本并传入内部凭据，避免递归。
if [ -z "${DEPLOY_COMMIT:-}" ]; then
  case "$mode" in
    all) exec python3 "$src/scripts/release-with-lm-detector.py" ;;
    --prepare-only) exec python3 "$src/scripts/release-with-lm-detector.py" --prepare-only ;;
    --activate-only) exec python3 "$src/scripts/release-with-lm-detector.py" --activate-only "$expected" ;;
  esac
fi
# 环境变量不是公开入口：拒绝意外继承的 DEPLOY_COMMIT，只有门禁传递的管道才可进入。
[[ "${DEPLOY_GATE_FD:-}" =~ ^[0-9]+$ ]] || { echo '禁止绕过发布前同步门禁' >&2; exit 1; }
read -r gate_commit gate_sha <&"$DEPLOY_GATE_FD" || { echo '发布门禁凭据无效' >&2; exit 1; }
exec {DEPLOY_GATE_FD}<&-
[[ "$DEPLOY_COMMIT" =~ ^[0-9a-f]{40}$ && "${DEPLOY_SHA:-}" =~ ^[0-9a-f]{4,40}$ ]] &&
  [ "$gate_commit" = "$DEPLOY_COMMIT" ] && [ "$gate_sha" = "$DEPLOY_SHA" ] || {
  echo '发布门禁提交不匹配' >&2; exit 1
}
if [ "$mode" = --activate-only ] && [ "$DEPLOY_COMMIT" != "$expected" ]; then
  echo '远端分支已变化，拒绝切换；请重新准备并演练目标提交' >&2; exit 1
fi
commit=$DEPLOY_COMMIT
sha=$DEPLOY_SHA

prefix=${branch//\//-}
tag="gpt-load:$prefix-$sha"
version="$prefix-$sha"
[[ "$version" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}$ ]] || {
  echo '分支名无法用作 Docker 镜像标签' >&2; exit 1
}

# 固定使用当前 Docker context 的默认 builder，禁止把构建转发到 SSH/TCP daemon。
if [ -n "${DOCKER_CONTEXT:-}" ]; then
  endpoint=$(docker context inspect "$DOCKER_CONTEXT" --format '{{.Endpoints.docker.Host}}')
else
  endpoint=${DOCKER_HOST:-$(docker context inspect --format '{{.Endpoints.docker.Host}}')}
fi
[[ "$endpoint" == unix://* ]] || { echo '发布需要本机 Unix socket Docker daemon' >&2; exit 1; }
export DOCKER_HOST="$endpoint"
unset DOCKER_CONTEXT

if [ "$mode" = --activate-only ]; then
  # 切换此前上传的镜像；验证照旧执行，切换不是绕开验证的捷径。
  docker image inspect "$tag" >/dev/null 2>&1 || {
    echo "本地没有待切换镜像: $tag；请先执行 scripts/deploy.sh $branch --prepare-only" >&2
    exit 1
  }
else
  arch=$(ssh vps-kl 'uname -m')
  case "$arch" in
    x86_64) platform=linux/amd64 ;;
    aarch64|arm64) platform=linux/arm64 ;;
    *) echo "不支持的服务器架构: $arch" >&2; exit 1 ;;
  esac
  echo "本地构建: $tag ($platform，提交 $commit)"
  docker buildx build --builder default --load --platform "$platform" \
    --build-arg "VERSION=$version" -t "$tag" "$src"
fi

echo "本地验证: $tag"
previous=$(ssh vps-kl "docker inspect gpt-load --format '{{.Image}}'")
[[ "$previous" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo '无法确定旧容器镜像 ID' >&2; exit 1; }
# 用真实旧镜像建库再演练升级；本地没有就先从服务器取回。
previous_local=$previous
if ! docker image inspect "$previous" >/dev/null 2>&1; then
  load_output=$(ssh vps-kl "docker save '$previous'" | docker load)
  printf '%s\n' "$load_output"
  previous_local=$(printf '%s\n' "$load_output" | sed -n \
    -e 's/^Loaded image ID: \(sha256:[0-9a-f]\{64\}\)$/\1/p' \
    -e 's/^Loaded image: \(sha256:[0-9a-f]\{64\}\)$/\1/p' | tail -n 1)
  if [ -z "$previous_local" ] && docker image inspect "$previous" >/dev/null 2>&1; then
    previous_local=$previous
  fi
  [[ "$previous_local" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo '无法确定本地旧镜像 ID' >&2; exit 1; }
fi
image_id=$(docker image inspect "$tag" --format '{{.Id}}')
[[ "$image_id" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo '无法确定本地镜像 ID' >&2; exit 1; }
python3 "$src/scripts/verify-built-image.py" \
  --image "$tag" --previous-image "$previous_local" --expected-version "$version"

archive=$(mktemp "${TMPDIR:-/tmp}/gpt-load-image.XXXXXXXX.tar")
trap 'rm -f "$archive"' EXIT
docker save "$tag" > "$archive"
# containerd 镜像存储以 OCI 清单摘要作为镜像 ID，classic 存储使用配置摘要。
# 上传前从归档清单推导服务器实际会得到的 ID，切换守卫才能跨存储驱动一致。
server_image_id=$(python3 - "$archive" "$tag" <<'PY'
import json
import sys
import tarfile

archive, tag = sys.argv[1], sys.argv[2]
try:
    with tarfile.open(archive) as image:
        try:
            index_file = image.extractfile("index.json")
        except KeyError:
            index_file = None
        if index_file is not None:
            manifests = json.load(index_file).get("manifests") or []
            name = tag if "/" in tag else "docker.io/library/" + tag
            short = tag.rsplit(":", 1)[-1]
            chosen = None
            for manifest in manifests:
                annotations = manifest.get("annotations") or {}
                if (
                    annotations.get("io.containerd.image.name") == name
                    or annotations.get("org.opencontainers.image.ref.name") == short
                ):
                    chosen = manifest
                    break
            if chosen is None and len(manifests) == 1:
                chosen = manifests[0]
            digest = (chosen or {}).get("digest", "")
            if digest.startswith("sha256:") and len(digest) == 71:
                print(digest)
except (OSError, tarfile.TarError, ValueError):
    pass
PY
)
server_image_id=${server_image_id:-$image_id}
[[ "$server_image_id" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo '无法确定服务器镜像 ID' >&2; exit 1; }

if [ "$mode" = --activate-only ]; then
  echo "使用已在服务器上的已验证镜像: $tag"
else
  echo "上传镜像: $tag"
  gzip -1 < "$archive" | ssh vps-kl 'docker load'
fi

if [ "$mode" = --prepare-only ]; then
  echo "准备完成，生产容器未切换: $tag (提交 $commit)"
  echo "需要切换时执行: scripts/deploy.sh $branch --activate-only $commit"
  exit 0
fi

# 镜像加载成功后才切换；脚本通过 stdin 发送，服务器不需要源码副本。
fast_mode=${DEPLOY_LITESTREAM_MODE:-}
if [ -n "$fast_mode" ] && [ "$fast_mode" != fast ]; then
  echo "未知 Litestream 发布模式: $fast_mode" >&2; exit 2
fi
case "${DEPLOY_BACKUP_MODE:-}" in
  '') ;;
  full|online)
    [ -z "$fast_mode" ] || { echo '备份模式不能与 Litestream 混用' >&2; exit 2; }
    if [ "$DEPLOY_BACKUP_MODE" = online ]; then fast_mode=online; fi ;;
  *) echo 'DEPLOY_BACKUP_MODE 仅支持 full 或 online' >&2; exit 2 ;;
esac
if [ "$fast_mode" = fast ]; then
  litestream_timeout=${DEPLOY_LITESTREAM_TIMEOUT:-30}
else
  litestream_timeout=
fi
litestream_config=${DEPLOY_LITESTREAM_CONFIG:-/etc/litestream/litestream.yml}
litestream_db=${DEPLOY_LITESTREAM_DB:-/app/data/gpt-load.db}
litestream_socket=${DEPLOY_LITESTREAM_SOCKET:-/app/data/.litestream.sock}
litestream_container=${DEPLOY_LITESTREAM_CONTAINER:-litestream-sidecar}
litestream_replica_dir=${DEPLOY_LITESTREAM_REPLICA_DIR:-}

# ssh 会拼接并再次解析远端命令；用 %q 保留空值和带空格的参数，避免参数折叠。
remote_args=(
  "$tag" "$server_image_id" "$previous" "$version"
  "$fast_mode" "$litestream_timeout"
  "$litestream_config" "$litestream_db" "$litestream_socket"
  "$litestream_container" "$litestream_replica_dir"
)
remote_command='bash -s --'
for arg in "${remote_args[@]}"; do
  printf -v quoted '%q' "$arg"
  remote_command+=" $quoted"
done
ssh vps-kl "$remote_command" < "$src/scripts/deploy-remote.sh"

echo '公网健康检查:'
public=$(curl -fsS --max-time 10 https://gptl.tanyaleoallen.online/health)
echo "$public"
case "$public" in
  *"\"version\":\"$version\""*) ;;
  *) echo "公网版本不是 $version" >&2; exit 1 ;;
esac
