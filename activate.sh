#!/usr/bin/env bash
# 用法: source /home/openmind/vllm_patch/activate.sh
# 作用: 将 /dev/shm 的共享内存访问重定向到 VLLM_SHM_DIR，无需修改 vLLM 源码。
# 注意: 必须使用 source 加载，不要直接执行。

if [ -n "${BASH_SOURCE:-}" ] && [ "${BASH_SOURCE[0]}" = "$0" ]; then
    echo "请使用 source 方式加载: source \"$0\"" >&2
    exit 1
fi

if [ -n "${BASH_SOURCE:-}" ]; then
    _vllm_patch_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
else
    _vllm_patch_dir="/home/openmind/vllm_patch"
fi
_vllm_patch_so="$_vllm_patch_dir/vllm_shm_redirect.so"

_vllm_min_gb="${VLLM_SHM_MIN_FREE_GB:-8}"
case "$_vllm_min_gb" in
    ''|*[!0-9]*)
        echo "[vllm_patch] 警告：VLLM_SHM_MIN_FREE_GB 必须为整数，改用默认值 8" >&2
        _vllm_min_gb=8
        ;;
esac
_vllm_min_kb=$((_vllm_min_gb * 1024 * 1024))
_vllm_devshm_kb="$(df -Pk /dev/shm 2>/dev/null | awk 'NR==2 {print $4}')"

if [ "${VLLM_PATCH_FORCE:-0}" != "1" ] && [ -n "$_vllm_devshm_kb" ] && [ "$_vllm_devshm_kb" -ge "$_vllm_min_kb" ]; then
    echo "[vllm_patch] /dev/shm 可用空间充足（$((_vllm_devshm_kb / 1024 / 1024)) GiB >= ${_vllm_min_gb} GiB），无需重定向。" >&2
    export VLLM_PATCH_ACTIVE=0
    unset _vllm_patch_dir _vllm_patch_so _vllm_min_gb _vllm_min_kb _vllm_devshm_kb
    return 0
fi

if [ ! -f "$_vllm_patch_so" ]; then
    echo "[vllm_patch] 未找到 $_vllm_patch_so，正在编译..." >&2
    if ! bash "$_vllm_patch_dir/build.sh" >&2; then
        echo "[vllm_patch] 编译失败，无法启用重定向。" >&2
        unset _vllm_patch_dir _vllm_patch_so _vllm_min_gb _vllm_min_kb _vllm_devshm_kb
        return 1 2>/dev/null || exit 1
    fi
fi

_vllm_choose_shm_dir() {
    local min_kb="$1"
    local best_dir="" best_kb=0
    local d p kb
    for d in /tmp/vllm_shm /var/tmp/vllm_shm "${HOME:-/tmp}/.cache/vllm_shm"; do
        p="$d"
        while [ ! -d "$p" ] && [ "$p" != "/" ]; do
            p="$(dirname "$p")"
        done
        kb="$(df -Pk "$p" 2>/dev/null | awk 'NR==2 {print $4}')"
        if [ -z "$kb" ]; then
            continue
        fi
        if [ "$kb" -ge "$min_kb" ]; then
            echo "$d"
            return 0
        fi
        if [ "$kb" -gt "$best_kb" ]; then
            best_dir="$d"
            best_kb="$kb"
        fi
    done
    if [ -n "$best_dir" ]; then
        echo "[vllm_patch] 警告：没有找到可用空间 >= $((min_kb / 1024 / 1024)) GiB 的候选目录，使用空间最大的 $best_dir" >&2
        echo "$best_dir"
    else
        echo "/tmp/vllm_shm"
    fi
}

_vllm_shm_dir="${VLLM_SHM_DIR:-}"
if [ -z "$_vllm_shm_dir" ]; then
    _vllm_shm_dir="$(_vllm_choose_shm_dir "$_vllm_min_kb")"
fi
_vllm_shm_dir="${_vllm_shm_dir%/}"
if [ -z "$_vllm_shm_dir" ]; then
    _vllm_shm_dir="/tmp/vllm_shm"
fi

case "$_vllm_shm_dir" in
    /dev/shm|/dev/shm/*)
        echo "[vllm_patch] 错误：VLLM_SHM_DIR 不能位于 /dev/shm 下，请换一个目录。" >&2
        unset _vllm_patch_dir _vllm_patch_so _vllm_min_gb _vllm_min_kb _vllm_devshm_kb _vllm_shm_dir
        unset -f _vllm_choose_shm_dir
        return 1 2>/dev/null || exit 1
        ;;
esac

if ! mkdir -p "$_vllm_shm_dir" 2>/dev/null; then
    echo "[vllm_patch] 错误：无法创建目录 $_vllm_shm_dir" >&2
    unset _vllm_patch_dir _vllm_patch_so _vllm_min_gb _vllm_min_kb _vllm_devshm_kb _vllm_shm_dir
    unset -f _vllm_choose_shm_dir
    return 1 2>/dev/null || exit 1
fi
if [ ! -w "$_vllm_shm_dir" ]; then
    echo "[vllm_patch] 错误：目录不可写 $_vllm_shm_dir" >&2
    unset _vllm_patch_dir _vllm_patch_so _vllm_min_gb _vllm_min_kb _vllm_devshm_kb _vllm_shm_dir
    unset -f _vllm_choose_shm_dir
    return 1 2>/dev/null || exit 1
fi

export VLLM_SHM_DIR="$_vllm_shm_dir"
case ":${LD_PRELOAD:-}:" in
    *vllm_shm_redirect.so*)
        ;;
    *)
        export LD_PRELOAD="${LD_PRELOAD:+$LD_PRELOAD:}$_vllm_patch_so"
        ;;
esac
export VLLM_PATCH_ACTIVE=1

echo "[vllm_patch] 已启用 /dev/shm 重定向。" >&2
echo "[vllm_patch] VLLM_SHM_DIR=$VLLM_SHM_DIR" >&2
echo "[vllm_patch] LD_PRELOAD=$LD_PRELOAD" >&2

unset _vllm_patch_dir _vllm_patch_so _vllm_min_gb _vllm_min_kb _vllm_devshm_kb _vllm_shm_dir
unset -f _vllm_choose_shm_dir
