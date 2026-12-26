#!/usr/bin/env python3
import os
import shutil
import sys
from multiprocessing import shared_memory


def main():
    shm_dir = os.environ.get("VLLM_SHM_DIR")
    if not shm_dir:
        print("错误：未设置 VLLM_SHM_DIR。请先 source activate.sh 或使用 run_vllm.sh。", file=sys.stderr)
        return 2
    if not os.path.isdir(shm_dir):
        print(f"错误：VLLM_SHM_DIR 不存在: {shm_dir}", file=sys.stderr)
        return 2

    print(f"VLLM_SHM_DIR = {shm_dir}")
    print(f"LD_PRELOAD = {os.environ.get('LD_PRELOAD', '')}")

    size = 128 * 1024 * 1024
    name = f"vllm_patch_test_{os.getpid()}"
    shm = shared_memory.SharedMemory(name=name, create=True, size=size)
    try:
        shm.buf[0] = 0x5A
        shm.buf[-1] = 0xA5
        real_entries = os.listdir("/dev/shm")
        assert name not in real_entries, f"真实 /dev/shm 中不应出现 {name}: {real_entries}"
        target_entries = os.listdir(shm_dir)
        assert name in target_entries, f"目标目录 {shm_dir} 中未找到 {name}: {target_entries}"

        shm2 = shared_memory.SharedMemory(name=name, create=False)
        try:
            assert shm2.buf[0] == 0x5A and shm2.buf[-1] == 0xA5
        finally:
            shm2.close()
        print(f"PASS: SharedMemory {size // (1024 * 1024)} MiB 创建、读写、重新打开成功")
    finally:
        shm.close()
        shm.unlink()

    direct = f"/dev/shm/vllm_patch_direct_{os.getpid()}"
    redirected = os.path.join(shm_dir, os.path.basename(direct))
    with open(direct, "wb") as f:
        f.write(b"hello-shm-redirect")
    try:
        assert os.path.exists(redirected), f"未重定向到 {redirected}"
        real_entries = os.listdir("/dev/shm")
        assert os.path.basename(direct) not in real_entries, "真实 /dev/shm 中不应出现重定向文件"
        with open(direct, "rb") as f:
            assert f.read() == b"hello-shm-redirect"
        assert os.stat(direct).st_size == len(b"hello-shm-redirect")
        assert os.access(direct, os.R_OK)
        print("PASS: open/stat/access 路径重定向成功")
    finally:
        try:
            os.unlink(direct)
        except FileNotFoundError:
            pass
    assert not os.path.exists(redirected), f"unlink 后文件仍存在: {redirected}"
    print("PASS: unlink 路径重定向成功")

    usage = shutil.disk_usage("/dev/shm")
    print(
        f"INFO: disk_usage('/dev/shm') total={usage.total / (1024 ** 3):.2f} GiB, "
        f"free={usage.free / (1024 ** 3):.2f} GiB"
    )
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
