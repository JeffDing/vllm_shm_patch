#!/usr/bin/env bash
# 用法: /home/openmind/vllm_patch/run_vllm.sh <命令> [参数...]
# 示例: /home/openmind/vllm_patch/run_vllm.sh vllm serve /workspace/models/Qwen4-35B-A3B ...
# 作用: 自动创建共享内存重定向目录、加载 LD_PRELOAD 补丁并运行命令，退出时清理临时目录。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$#" -eq 0 ]; then
    echo "用法: $0 <命令> [参数...]" >&2
    echo "示例: $0 vllm serve /workspace/models/Qwen4-35B-A3B --host 127.0.0.1 --port 8000 ..." >&2
    exit 2
fi

if [ -n "${VLLM_SHM_DIR:-}" ]; then
    SHM_DIR="$VLLM_SHM_DIR"
    mkdir -p "$SHM_DIR"
    cleanup() { :; }
else
    BASE_DIR="${VLLM_SHM_BASE_DIR:-/tmp}"
    mkdir -p "$BASE_DIR"
    SHM_DIR="$(mktemp -d "${BASE_DIR%/}/vllm_shm.XXXXXX")"
    cleanup() {
        if [ -n "${SHM_DIR:-}" ] && [ -d "$SHM_DIR" ]; then
            rm -rf -- "$SHM_DIR" || true
        fi
    }
fi
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export VLLM_SHM_DIR="$SHM_DIR"

source "$SCRIPT_DIR/activate.sh"

if [ "${VLLM_PATCH_ACTIVE:-0}" = "1" ]; then
    echo "[vllm_patch] 共享内存重定向目录: $VLLM_SHM_DIR" >&2
else
    echo "[vllm_patch] 未启用共享内存重定向（/dev/shm 空间充足）。" >&2
fi

set +e
"$@"
status=$?
set -e
exit "$status"
