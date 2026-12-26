#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CC="${CC:-gcc}"
if ! command -v "$CC" >/dev/null 2>&1; then
    echo "错误：未找到编译器 $CC，请先安装 gcc。" >&2
    exit 1
fi

"$CC" -shared -fPIC -O2 -Wall -Wextra \
    -o vllm_shm_redirect.so vllm_shm_redirect.c -ldl -lpthread

echo "编译成功: $SCRIPT_DIR/vllm_shm_redirect.so"
