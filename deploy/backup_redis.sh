#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || $EUID -ne 0 ]]; then
    echo "Usage: sudo bash deploy/backup_redis.sh /path/to/compose.env /path/to/private-backups" >&2
    exit 2
fi

runtime_env=$(realpath -- "$1")
backup_dir=$2
root_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
compose=(docker compose --project-directory "$root_dir" --env-file "$runtime_env")
redis_id=$("${compose[@]}" ps -q redis)
dispatcher_id=$("${compose[@]}" ps -q dispatcher)
if [[ -z $redis_id || -z $dispatcher_id ]]; then
    echo 'Both Redis and dispatcher must be running before backup' >&2
    exit 1
fi

umask 077
mkdir -p -- "$backup_dir"
if [[ $(stat -c '%u:%a' -- "$backup_dir") != 0:700 ]]; then
    echo 'The backup directory must be owned by root and have mode 0700' >&2
    exit 1
fi
backup=$(mktemp --suffix=.tar.gz "$backup_dir/redis-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXXXX")
complete=0

finish() {
    local status=$?
    if [[ $complete == 0 ]]; then
        rm -f -- "$backup"
    fi
    "${compose[@]}" up -d --wait --wait-timeout 75 || status=1
    exit "$status"
}
trap finish EXIT

"${compose[@]}" stop dispatcher redis
docker cp "$redis_id:/data/." - | gzip -n > "$backup"
tar -tzf "$backup" > /dev/null
complete=1
sha256sum -- "$backup"
