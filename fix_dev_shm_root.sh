#!/usr/bin/env bash
# 有 root 权限时使用：直接扩容 /dev/shm（性能优于 LD_PRELOAD 重定向）。
# 用法: sudo /home/openmind/vllm_patch/fix_dev_shm_root.sh [大小，默认 32G]
set -euo pipefail

SIZE="${1:-32G}"

if [ "$(id -u)" -ne 0 ]; then
    echo "错误：需要 root 权限。请使用: sudo $0 $SIZE" >&2
    exit 1
fi

echo "[vllm_patch] 当前 /dev/shm:"
df -h /dev/shm || true

if ! mount -o remount,size="$SIZE" /dev/shm 2>/dev/null; then
    echo "[vllm_patch] remount 失败（容器可能缺少 CAP_SYS_ADMIN），尝试挂载新的 tmpfs..."
    mount -t tmpfs -o "size=$SIZE,mode=1777" tmpfs /dev/shm
fi

echo "[vllm_patch] 调整后的 /dev/shm:"
df -h /dev/shm
