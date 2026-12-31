#!/usr/bin/env python3
import os
import shutil
import socket
import stat
import sys
import tempfile
import threading
from multiprocessing import shared_memory


REAL_SHM = "/proc/self/root/dev/shm"


def real_shm_entries():
    return set(os.listdir(REAL_SHM))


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
        assert name not in real_shm_entries(), f"真实 /dev/shm 中不应出现 {name}"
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
        assert os.path.basename(direct) not in real_shm_entries(), "真实 /dev/shm 中不应出现重定向文件"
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

    # 目录 / FIFO 重定向（vllm-omni SharedMemoryConnector 依赖）
    base_name = f"vllm_patch_dir_{os.getpid()}"
    d = f"/dev/shm/{base_name}"
    real_d = f"{REAL_SHM}/{base_name}"
    target_d = os.path.join(shm_dir, base_name)
    try:
        os.makedirs(d, mode=0o700, exist_ok=True)
        assert os.path.isdir(target_d), f"目录未重定向到 {target_d}"
        assert not os.path.exists(real_d), f"真实 /dev/shm 中不应出现目录 {real_d}"
        fifo = f"{d}/wake_fifo"
        os.mkfifo(fifo, 0o600)
        assert os.path.exists(os.path.join(target_d, "wake_fifo"))
        assert not os.path.exists(os.path.join(real_d, "wake_fifo"))
        assert stat.S_ISFIFO(os.stat(fifo).st_mode)
        assert os.listdir(d) == ["wake_fifo"], f"opendir 未重定向: {os.listdir(d)}"
        print("PASS: mkdir/mkfifo/opendir/rmdir 目录重定向成功")
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert not os.path.exists(target_d), f"rmtree 后目录仍存在: {target_d}"
    print("PASS: rmtree 清理重定向目录成功")

    # tempfile.mkdtemp(dir="/dev/shm") + AF_UNIX socket bind/connect 重定向
    sock_dir = tempfile.mkdtemp(prefix="vllm_patch_sock_", dir="/dev/shm")
    sock_path = os.path.join(sock_dir, "s.sock")
    real_sock_dir = REAL_SHM + "/" + os.path.basename(sock_dir)
    target_sock_dir = os.path.join(shm_dir, os.path.basename(sock_dir))
    try:
        assert os.path.isdir(target_sock_dir), f"mkdtemp 未重定向到 {target_sock_dir}"
        assert not os.path.exists(real_sock_dir), f"真实 /dev/shm 中不应出现 {real_sock_dir}"

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(sock_path)
        srv.listen(1)
        assert os.path.exists(os.path.join(target_sock_dir, "s.sock")), "socket 文件未重定向"
        assert not os.path.exists(os.path.join(real_sock_dir, "s.sock")), "真实 /dev/shm 中出现了 socket"

        received = []

        def client():
            c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            c.connect(sock_path)
            c.sendall(b"ping-shm")
            received.append(c.recv(64))
            c.close()

        t = threading.Thread(target=client)
        t.start()
        conn, _ = srv.accept()
        data = conn.recv(64)
        conn.sendall(b"pong:" + data)
        conn.close()
        t.join(timeout=5)
        assert received == [b"pong:ping-shm"], f"socket 通信失败: {received}"
        srv.close()
        print("PASS: tempfile + Unix Socket bind/connect 重定向成功")
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    assert not os.path.exists(target_sock_dir), f"清理后目录仍存在: {target_sock_dir}"

    usage = shutil.disk_usage("/dev/shm")
    print(
        f"INFO: disk_usage('/dev/shm') total={usage.total / (1024 ** 3):.2f} GiB, "
        f"free={usage.free / (1024 ** 3):.2f} GiB"
    )
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
