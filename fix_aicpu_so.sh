#!/usr/bin/env bash
# 修复 Ascend NPU 设备侧 AICPU kernel so（libcpu_kernels.so）缺失问题。
# 支持任意卡数（4 卡 / 8 卡）：不传参数时自动按可见设备确定要修复的设备列表。
#
# 现象：vLLM 在 warmup/推理时报
#   errcode:11002, msg:open so failed ... soName=libcpu_kernels.so, kernelName=MaskedFill
# 原因：当前 CANN 9.3.0.P253 只安装了 Ascend-aicpu_legacy.tar.gz，没有
#   Ascend-aicpu_syskernels.tar.gz；TSD 无法把 AICPU 包下发给设备，设备侧
#   /usr/lib64/aicpu_kernels/0/aicpu_kernels_device/libcpu_kernels.so 不存在。
#
# 办法（不修改 vLLM/CANN 安装文件、不需要 sudo）：
#   1. 把同版本的 Ascend-aicpu_legacy.tar.gz 以 Ascend-aicpu_syskernels.tar.gz 的名字
#      软链接到临时包目录；
#   2. 设置 ASCEND_AICPU_PATH 指向该目录，对每张设备跑一个触发 AICPU 算子的
#      python 小程序：TSD 检查到设备 checkcode 与包不同 → 通过 hdc 发送该包 →
#      设备侧自动解压安装 libcpu_kernels.so（发送后进程会卡在 wait package info
#      response，用 timeout 杀掉即可）；
#   3. 等 20 秒后验证每张卡的 masked_fill_ 算子在 NPU 上执行成功。
#
# 用法：
#   /home/openmind/vllm_patch/fix_aicpu_so.sh              # 自动：修所有可见设备
#   /home/openmind/vllm_patch/fix_aicpu_so.sh 0 1          # 只修指定逻辑设备
#   ASCEND_VISIBLE_DEVICES=0-7 /home/openmind/vllm_patch/fix_aicpu_so.sh   # 8 卡
#
# 未传参数时，可见设备数 N 的确定顺序：
#   1) ASCEND_RT_VISIBLE_DEVICES（vLLM 实际使用的映射，逗号分隔，如 0,1,...,7）
#   2) ASCEND_VISIBLE_DEVICES（支持逗号与 a-b 范围，如 0,1,2,3,4,5,6,7 或 0-7）
#   3) nsm-i info 中的 NPU 芯片数
# 设备号为逻辑设备号（torch.npu.set_device 用的编号），等于可见列表的下标 0..N-1。
# 已正常的设备会先被验证跳过；只对还失败的设备下发包。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CANN_HOME="${ASCEND_HOME:-/usr/local/Ascend/cann-9.3.0.P253}"
LEGACY_PKG="$CANN_HOME/opp/Ascend/aicpu/Ascend-aicpu_legacy.tar.gz"

SEND_TIMEOUT="${AICPU_SEND_TIMEOUT:-15}"
VERIFY_TIMEOUT="${AICPU_VERIFY_TIMEOUT:-90}"
WAIT_SECONDS="${AICPU_WAIT_SECONDS:-20}"
MAX_ROND="${AICPU_MAX_ROND:-3}"

if [ ! -f "$LEGACY_PKG" ]; then
    echo "[fix_aicpu_so] 找不到 AICPU 包: $LEGACY_PKG" >&2
    exit 1
fi

# 从可见设备字符串（逗号分隔，可含 a-b 范围）计算设备数
vis_count() {
    local vis="$1" count=0 part from to
    vis="$(echo "$vis" | tr ',' ' ')"
    for part in $vis; do
        case "$part" in
            *-*)
                from="${part%-*}"
                to="${part#*-}"
                count=$((count + to - from + 1))
                ;;
            *)
                count=$((count + 1))
                ;;
        esac
    done
    echo "$count"
}

# 确定设备列表
if [ -n "$*" ]; then
    DEVICES="$*"
else
    N=""
    if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then
        N="$(vis_count "$ASCEND_RT_VISIBLE_DEVICES")"
    elif [ -n "${ASCEND_VISIBLE_DEVICES:-}" ]; then
        N="$(vis_count "$ASCEND_VISIBLE_DEVICES")"
    else
        N="$(npu-smi info 2>/dev/null | grep -cE '^\| [0-9]+ +[0-9]+[A-Z]' || true)"
    fi
    if [ -z "$N" ] || [ "$N" -le 0 ]; then
        echo "[fix_aicpu_so] 无法确定可见设备数；请传设备号参数或设置 ASCEND_VISIBLE_DEVICES" >&2
        exit 1
    fi
    DEVICES="$(seq 0 $((N - 1)) | tr '\n' ' ')"
fi

echo "[fix_aicpu_so] 待检查设备: $DEVICES"

# 建立临时包目录：把 legacy 包软链接成 TSD 期望的 syskernels 包名
PKG_DIR="${VLLM_SHM_BASE_DIR:-/tmp}/aicpu_syskernels_fix"
mkdir -p "$PKG_DIR/opp/Ascend/aicpu"
ln -sfn "$LEGACY_PKG" "$PKG_DIR/opp/Ascend/aicpu/Ascend-aicpu_syskernels.tar.gz"

PY_TEST_FILE="$PKG_DIR/aicpu_maskedfill_test.py"
cat > "$PY_TEST_FILE" <<'EOF'
import sys, torch, torch_npu

d = int(sys.argv[1])
torch.npu.set_device(d)
x = torch.zeros(16, dtype=torch.int64, device=f'npu:{d}')
m = torch.ones(16, dtype=torch.bool, device=f'npu:{d}')
x.masked_fill_(m, 1)
torch.npu.synchronize()
print(f'dev{d} MaskedFill OK', x.cpu().tolist())
EOF

verify_dev() {
    local d="$1"
    timeout "$VERIFY_TIMEOUT" python3 "$PY_TEST_FILE" "$d" 2>&1 | grep -q "MaskedFill OK"
}

send_pkg() {
    local d="$1"
    # 发送包后进程会卡在 wait package info response，用 timeout 结束它
    ASCEND_AICPU_PATH="$PKG_DIR" timeout "$SEND_TIMEOUT" python3 "$PY_TEST_FILE" "$d" >/dev/null 2>&1 || true
}

# 先验证：已正常的设备跳过，避免重复下发
PENDING=""
for d in $DEVICES; do
    echo "[fix_aicpu_so] 设备$d: 验证 MaskedFill ..."
    if verify_dev "$d"; then
        echo "[fix_aicpu_so] 设备$d: 已正常"
    else
        PENDING="$PENDING $d"
    fi
done

ROND=1
while [ -n "$PENDING" ] && [ "$ROND" -le "$MAX_ROND" ]; do
    if [ "$ROND" -eq 1 ]; then
        for d in $PENDING; do
            echo "[fix_aicpu_so] 设备$d: 下发 AICPU 包 ..."
            send_pkg "$d"
        done
    fi
    sleep "$WAIT_SECONDS"
    NEXT=""
    for d in $PENDING; do
        echo "[fix_aicpu_so] 设备$d: 第 $ROND 轮验证 MaskedFill ..."
        if verify_dev "$d"; then
            echo "[fix_aicpu_so] 设备$d: OK"
        else
            NEXT="$NEXT $d"
        fi
    done
    PENDING="$NEXT"
    ROND=$((ROND + 1))
done

if [ -n "$PENDING" ]; then
    echo "[fix_aicpu_so] 以下设备仍失败:$PENDING；请检查 ~/ascend/log/run/device-<d>/ 日志" >&2
    exit 1
fi

echo "[fix_aicpu_so] 全部设备 OK: $DEVICES"
exit 0
