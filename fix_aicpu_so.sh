#!/usr/bin/env bash
# 修复 Ascend NPU 设备侧 AICPU kernel so（libcpu_kernels.so）缺失问题。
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
#   /home/openmind/vllm_patch/fix_aicpu_so.sh [逻辑设备号 ...]
#   不传参数时默认检查并修复 0 1 2 3（对应 ASCEND_VISIBLE_DEVICES=0,3,4,5 的四张卡）。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CANN_HOME="${ASCEND_HOME:-/usr/local/Ascend/cann-9.3.0.P253}"
LEGACY_PKG="$CANN_HOME/opp/Ascend/aicpu/Ascend-aicpu_legacy.tar.gz"

if [ ! -f "$LEGACY_PKG" ]; then
    echo "找不到 AICPU 包: $LEGACY_PKG" >&2
    exit 1
fi

if [ -n "$*" ]; then
    DEVICES="$*"
else
    DEVICES="0 1 2 3"
fi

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

for d in $DEVICES; do
    echo "[fix_aicpu_so] 设备$d: 尝试下发 AICPU 包 ..."
    # 发送包的进程会卡在 wait package info response，用 timeout 15 结束它
    ASCEND_AICPU_PATH="$PKG_DIR" timeout 15 python3 "$PY_TEST_FILE" "$d" >/dev/null 2>&1 || true
done

sleep 20

RESULT=0
for d in $DEVICES; do
    echo "[fix_aicpu_so] 设备$d: 验证 MaskedFill ..."
    if timeout 90 python3 "$PY_TEST_FILE" "$d" 2>&1 | grep -q "MaskedFill OK"; then
        echo "[fix_aicpu_so] 设备$d: OK"
    else
        echo "[fix_aicpu_so] 设备$d: 仍失败，请检查 ~/ascend/log/run/device-$d/ 日志" >&2
        RESULT=1
    fi
done
exit $RESULT
