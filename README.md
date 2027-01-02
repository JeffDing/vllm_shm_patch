# vLLM `/dev/shm` 空间不足通用补丁

## 问题原因

vLLM V1（以及 `multiprocessing.shared_memory`、`ShmRingBuffer`、PyTorch 共享内存等）会在 `/dev/shm` 下创建较大的共享内存文件。容器默认的 `/dev/shm` 往往只有 64MB，启动时会报错，例如：

- `OSError: [Errno 28] No space left on device`
- `Bus error` / `SIGBUS`
- `Unable to create shared memory`
- 初始化阶段卡住或超时

本目录提供**不修改 vLLM 源码**的通用补丁方案。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `vllm_shm_redirect.c` | LD_PRELOAD 共享库源码，把 `/dev/shm` 路径访问（含目录、FIFO、Unix Socket）透明重定向到 `VLLM_SHM_DIR` |
| `vllm_shm_redirect.so` | 编译好的共享库（aarch64 Linux，glibc） |
| `build.sh` | 重新编译共享库 |
| `activate.sh` | 用 `source` 加载，设置 `LD_PRELOAD` 和 `VLLM_SHM_DIR` |
| `run_vllm.sh` | 包装启动脚本：自动创建临时重定向目录、加载补丁、运行命令并在退出时清理 |
| `test_redirect.py` | 验证补丁是否生效的测试脚本 |
| `fix_dev_shm_root.sh` | 有 root 权限时直接扩容 `/dev/shm` 的脚本（性能最佳） |
| `fix_aicpu_so.sh` | 修复设备侧 AICPU kernel so（`libcpu_kernels.so`）缺失（自动适配 4/8 卡），见文末附节 |
| `sitecustomize.py` | NPU 运行时兼容补丁（Python 启动自动加载）：把 CUDA-only 第三方库（stepaudio2 等）的 `.cuda()` / `device='cuda'` / `autocast('cuda')` / `torch.cuda.*` 重定向到 NPU，并为 `torchaudio.load` 提供 soundfile 后端。配合 `PYTHONPATH` 注入使用，见 MiniCPM-o 5.5 部署节 |
| `test_duplex_smoke.py` | MiniCPM-o 5.5 duplex 全链路（Thinker+Talker+TTS）端到端冒烟脚本 |
| `backup_stepaudio2_old/` | 升级 minicpmo-utils 2.0.2 前的旧版 stepaudio2 备份（其 HiFT 结构与 5.5 资产不匹配，勿直接使用） |

## 方案一：有 root 权限，直接扩容 `/dev/shm`（推荐）

这是性能最好、最彻底的方案：

```bash
sudo /home/openmind/vllm_patch/fix_dev_shm_root.sh 32G
df -h /dev/shm
```

然后按原命令启动 vLLM 即可，不需要加载 `LD_PRELOAD`。

如果是在 Docker/Kubernetes 中启动容器，建议在容器层面解决：

- Docker：`--shm-size=32g`
- Kubernetes：挂载 `emptyDir`，`medium: Memory` 到 `/dev/shm`（大小按需设置）

如果脚本报 `remount` 失败（容器缺少 `CAP_SYS_ADMIN`），请使用下面的方案二。

## 方案二：无 root 权限，LD_PRELOAD 透明重定向（通用）

原理：通过 `LD_PRELOAD` 加载 `vllm_shm_redirect.so`，拦截 `shm_open`、`shm_unlink`、`open/openat`、`unlink/unlinkat`、`stat/fstatat/statx`、`access`、`statvfs/statfs`、`rename/renameat/renameat2`，以及目录与 IPC 相关的 `mkdir/mkdirat`、`rmdir`、`mkfifo/mkfifoat`、`opendir`、`chmod/fchmodat`、`chdir`、`truncate`、`bind/connect`（AF_UNIX），把 `/dev/shm/...` 的访问统一透明重定向到 `VLLM_SHM_DIR`（默认 `/tmp/vllm_shm`）。vLLM 源码和系统 `/dev/shm` 挂载都不需要修改。

> 早期版本只拦截了文件读写相关函数，没有拦截 `mkdir/mkfifo/opendir/bind` 等目录与 Unix Socket 操作。vllm-omni 的 `SharedMemoryConnector` 会在 `/dev/shm` 下创建可见性目录、唤醒 FIFO 和锁文件，并可能由 `api_server_shared_dir` 在 `/dev/shm` 下创建带 Unix Socket 的临时目录；旧补丁会导致这些路径一部分落在真实 `/dev/shm`、一部分落在 `VLLM_SHM_DIR`，从而出现 `SharedMemoryConnector cannot see stage ... shared memory` 或连接失败。当前版本已统一重定向，适用于 MiniMax-H3 等多阶段 omni 部署。

### 方式 A：使用 `run_vllm.sh` 包装原命令（推荐）

在你的原命令前加上 `/home/openmind/vllm_patch/run_vllm.sh` 即可，保留原来的所有 `export`：

```bash
export VLLM_ALL2ALL_BACKEND=none
export VLLM_USE_V1=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=600

export PYTHONHASHSEED=0
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=768
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ASCEND_VISIBLE_DEVICES=0,3,4,5   # 可见设备（按实际卡号改；8 卡可用 0-7）

/home/openmind/vllm_patch/run_vllm.sh vllm serve /home/openmind/models/Qwen4-35B-A3B \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name Qwen4 \
    --trust-remote-code \
    --dtype bfloat16 \
    -tp 2 \
    --enable-expert-parallel \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448}}' \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 128 \
    --additional-config '{"engram_config":{"cpu_offload":false}}'
```

> **必须带上的启动参数**（缺了会在启动时报错）：
> - `--additional-config '{"engram_config":{"cpu_offload":false}}'`：当前驱动 24.1.rc2.1 不支持 UVA host 注册，不加会报 `aclrtHostRegisterV2 failed: rc=207000`；
> - `--max-model-len 4096 --gpu-memory-utilization 0.95 --max-num-seqs 128`：限制显存/KV 分配，避免超出 NPU 显存或触发 KV cache/Mamba 限制；
> - 模型路径按实际目录填写（本机为 `/home/openmind/models/Qwen4-35B-A3B`，`/workspace/models/...` 在本机不存在）。

`run_vllm.sh` 会自动：

1. 在 `/tmp` 下创建临时目录 `/tmp/vllm_shm.XXXXXX`（可用 `VLLM_SHM_BASE_DIR` 改基目录）；
2. 设置 `VLLM_SHM_DIR` 并追加 `LD_PRELOAD`；
3. 运行你传入的命令；
4. 命令退出时自动清理临时目录。

如果 `.so` 不存在，`run_vllm.sh` / `activate.sh` 会自动调用 `build.sh` 编译。

### 方式 B：`source activate.sh` 后运行原命令

```bash
source /home/openmind/vllm_patch/activate.sh
# 然后直接运行原来的 vllm serve 命令
vllm serve /home/openmind/models/Qwen4-35B-A3B \
    --host 127.0.0.1 \
    --port 8000 \
    --served-model-name Qwen4 \
    --trust-remote-code \
    --dtype bfloat16 \
    -tp 2 \
    --enable-expert-parallel \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --limit-mm-per-prompt '{"image":{"count":1,"width":448,"height":448}}' \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 128 \
    --additional-config '{"engram_config":{"cpu_offload":false}}'
```

`activate.sh` 默认使用固定目录 `/tmp/vllm_shm`。退出 vLLM 后，确认没有进程再使用它，再手动清理：

```bash
rm -rf /tmp/vllm_shm
```

也可以先指定自己的目录：

```bash
export VLLM_SHM_DIR=/data/vllm_shm   # 需要有足够空间且可写，不能位于 /dev/shm 下
source /home/openmind/vllm_patch/activate.sh
```

## 验证补丁

```bash
/home/openmind/vllm_patch/run_vllm.sh python3 /home/openmind/vllm_patch/test_redirect.py
```

看到 `ALL PASS` 表示 128MB 共享内存创建/读写、`open`/`stat`/`access`/`unlink`、`mkdir`/`mkfifo`/`opendir`/`rmtree`、`tempfile.mkdtemp(dir="/dev/shm")` + Unix Socket `bind/connect` 重定向均正常，且真实 `/dev/shm` 中没有残留测试文件。

也可以手动编译并验证：

```bash
cd /home/openmind/vllm_patch
./build.sh
LD_PRELOAD=/home/openmind/vllm_patch/vllm_shm_redirect.so \
VLLM_SHM_DIR=/tmp/vllm_shm_test \
python3 /home/openmind/vllm_patch/test_redirect.py
```

## 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `VLLM_SHM_DIR` | 自动选择，通常 `/tmp/vllm_shm` | 重定向目标目录，必须有足够空间且可写；不能位于 `/dev/shm` 下 |
| `VLLM_SHM_BASE_DIR` | `/tmp` | `run_vllm.sh` 创建临时重定向目录的父目录 |
| `VLLM_SHM_MIN_FREE_GB` | `8` | `activate.sh` 判断 `/dev/shm` 是否已经足够的阈值（整数 GiB）；足够时不启用重定向 |
| `VLLM_PATCH_FORCE` | `0` | 设为 `1` 时强制启用重定向，即使 `/dev/shm` 空间充足 |
| `VLLM_PATCH_ACTIVE` | 脚本设置 | `1` 表示已启用重定向，`0` 表示未启用 |

## 附：MiniCPM-o 5.5（Ascend 910B2）部署指南

MiniCPM-o 5.5 的 duplex 语音模式（Thinker + Talker + TTS 全链路）在 Ascend 910B2 上无法直接启动：TTS 的第三方 `stepaudio2` 包内有 28 处硬编码 CUDA，而本机是 torch(CPU 构建) + torch_npu 环境，stage2 启动即崩（`Torch not compiled with CUDA enabled`）。上游 NPU CI 只验证过 Thinker-only，完整 TTS 链路无官方支持。以下方案**不修改任何项目源码**，全部通过外部补丁解决，已实测端到端跑通（语音合成有输出）。

### 前置条件

| 项 | 要求 |
| --- | --- |
| 硬件 | Ascend 910B2 × 4（driver 24.1.rc2.1 + CANN 9.3.0.P253） |
| 三包版本 | vllm 0.36.0 / vllm-omni 0.36.0rc2.dev172+gee5a96127 / vllm-ascend 0.30.0.post2.dev1409（三包版本必须对齐，详见 git 记录） |
| minicpmo-utils | `pip install --no-deps minicpmo-utils==2.0.2`（CI 同款；其 stepaudio2 的 Token2wav 与 5.5 的 causal vocoder 资产结构自洽，旧版 0.1.0 会 size mismatch） |
| 模型 | `/home/openmind/models/MiniCPM`（含 `assets/token2wav_causal_vocoder/`，TTS 资产在此） |
| 部署配置 | `/home/openmind/vllm_minicpm/vllm-omni/recipes/OpenBMB/MiniCPM-o-5_5-910B2.yaml`（TP4 占满 4 卡，可按需改并发参数） |
| NPU 补丁 | 本目录 `sitecustomize.py`（已就位，无需操作） |

### 拉起服务

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3

PYTHONPATH=/home/openmind/vllm_patch:$PYTHONPATH \
/home/openmind/vllm_patch/run_vllm.sh vllm serve /home/openmind/models/MiniCPM \
  --deploy-config /home/openmind/vllm_minicpm/vllm-omni/recipes/OpenBMB/MiniCPM-o-5_5-910B2.yaml \
  --parallel-stage-init \
  --trust-remote-code \
  --host 127.0.0.1 \
  --stage-init-timeout 650 \
  --init-timeout 750 \
  --port 8000 \
  --omni
```

要点：

- **`PYTHONPATH` 只能追加、不能覆盖**：`$PYTHONPATH` 里已有 CANN 的 `acl` 模块路径，覆盖后所有 NPU worker 会报 `No module named 'acl'`。若当前 shell 本来没有 `PYTHONPATH`，直接写 `PYTHONPATH=/home/openmind/vllm_patch`。
- `sitecustomize.py` 由 Python 解释器启动时自动加载（vllm 的所有 spawn 子进程同样继承生效），日志中应出现 `[npu_compat] 已启用 CUDA->NPU 运行时重定向 ...`。
- 初始化约 4–6 分钟（三 stage 并行加载，stage0 为 TP4）。看到 `Application startup complete` 即就绪；启动日志中不应出现 `gamma is on cpu`。
- 该服务为 duplex 语音模式：语音会话走 `/v1/realtime` WebSocket；`/v1/chat/completions`、`/v1/audio/speech` 等 HTTP 端点不可用（返回 404 属正常）。

### 验证服务

```bash
# 1. 模型已注册
curl -s http://127.0.0.1:8000/v1/models

# 2. duplex 全链路冒烟（发一段语音，验证 Thinker+Talker+TTS 全链路，audio_bytes > 0 即通过）
PYTHONPATH=/home/openmind/vllm_patch:$PYTHONPATH \
    python3 /home/openmind/vllm_patch/test_duplex_smoke.py
```

`test_duplex_smoke.py` 默认连 `ws://127.0.0.1:8000/v1/realtime`、模型 `/home/openmind/models/MiniCPM`，输入音频取自 vllm-omni 仓库 `tests/assets/minicpmo_4_5/duplex_recognition/input_16k.wav`（如无则先在该目录 `tar xJf inputs.tar.xz` 解压）。改端口/模型/音频直接编辑脚本头部的常量。

### 停止服务

按 PID 精确清理（**不要**用 `pkill -f vllm` 这类模式匹配，会把命令行里含 "vllm" 字样的当前 shell 一起杀掉）：

```bash
ps aux | grep -E "vllm serve|EngineCore" | grep -v grep | awk '{print $2}' > /tmp/vllm_pids.txt
while read p; do kill "$p" 2>/dev/null; done < /tmp/vllm_pids.txt
```

### 常见问题

| 现象 | 原因 / 处理 |
| --- | --- |
| `gamma is on cpu`（stage0/stage1 崩） | `sitecustomize.py` 未加载：确认 `PYTHONPATH` 含补丁目录、启动日志出现 `[npu_compat]` 行 |
| `No module named 'acl'` | `PYTHONPATH` 被覆盖、丢失 CANN 路径：改为追加（`补丁路径:$PYTHONPATH`） |
| `Torch not compiled with CUDA enabled` | 补丁未生效或 stepaudio2 为旧版：确认 minicpmo-utils==2.0.2 且补丁已加载 |
| `libnvrtc.so.13` / torchcodec `OSError` | torchaudio 的 soundfile fallback 未生效：确认补丁加载日志 |
| `Address already in use` | 残留进程占用端口：按上面"停止服务"的 PID 方式清理后重启 |
| 补丁临时禁用 | 环境变量 `VLLM_NPU_COMPAT=0`（真 CUDA 环境下补丁自动 no-op，无需手动禁用） |

### 补丁通用性与对其他模型的影响

`sitecustomize.py` 是守门式通用补丁，不绑定 MiniCPM，重定向的是通用 CUDA 语义，对正常 NPU 模型（Qwen、DeepSeek 等）基本透明：

**三重护栏**：

1. 只在 `torch.cuda` 不可用且 `torch_npu` 可用时安装——真 CUDA 环境、纯 CPU 环境完全 no-op；
2. 环境变量 `VLLM_NPU_COMPAT=0` 一键禁用；
3. **按 `PYTHONPATH` 注入生效**——启动命令不携带补丁路径前缀就完全不加载。

**语义上只重定向 CUDA**：`.cuda()` / `device='cuda'` / `autocast('cuda')` / `torch.cuda.*` 映射到对应 NPU；显式 `device='npu'` / `'cpu'` 的代码、CPU 上下文、`*_like` 跟随输入等语义均原样保留（已通过 30 项单元测试校准）。正常 NPU 模型不会调用 CUDA 语义，补丁全部穿透；vllm-ascend 自身的 NPU 适配代码也不经过这些调用点。

**三个边界点**：

1. `torchaudio.load` 的 soundfile 后端格式覆盖比 torchcodec 窄（wav/flac/ogg 没问题，冷门压缩格式可能失败）；
2. 所有工厂函数 / `to()` 调用多一层 Python wrapper（微秒级），NPU 推理热路径上可忽略，极端性能敏感场景可自行测量；
3. CPU 版 torch 下 `.cuda()` 原本抛 AssertionError，补丁后改为成功移到 NPU——若有代码依赖该异常做分支，行为会变（极少见）。

**实践建议**：

- **部署其他模型**：启动命令不带 `PYTHONPATH=/home/openmind/vllm_patch:...` 前缀即可，零影响；
- **其他模型也依赖 CUDA-only 第三方库**：本补丁可直接复用，无需改一行；
- **避免**把补丁路径写进全局环境变量（如 `~/.bashrc` 的 `PYTHONPATH`），那会波及所有 Python 进程；按启动命令注入的作用域是精确的。

## 附：MiniMax-H3（vllm-omni）启动示例

MiniMax-H3 的 T2VA/FL2VA 多阶段流水线默认使用 `SharedMemoryConnector`（阶段间通过 `/dev/shm` 传数据，并在 `/dev/shm` 下创建可见性目录、FIFO 和 Unix Socket），同时 vLLM/omni 还会创建较大的 POSIX 共享内存段，64MB 的 `/dev/shm` 必然不足。

在保留原命令全部参数的前提下，只在最前面加上 `/home/openmind/vllm_patch/run_vllm.sh`：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export DLO_RESIDENT_LAYERS=0
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=18000
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=18000

/home/openmind/vllm_patch/run_vllm.sh vllm serve /home/openmind/models/MiniMax-H3 \
  --omni \
  --task-type t2va \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --text-encoder-tp-size 2 \
  --vae-patch-parallel-size 2 \
  --vae-parallel-mode tile \
  --vae-use-tiling \
  --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather \
  --dlo-resident-layers ${DLO_RESIDENT_LAYERS} \
  --enforce-eager
```

注意：

- 必须让整个部署（包括所有 `spawn` 子进程）继承同一个 `VLLM_SHM_DIR` 和 `LD_PRELOAD`；`run_vllm.sh` 会自动做到这一点。不要只给主进程加、也不要用不同目录分别启动各阶段，否则阶段间无法通过共享内存通信。
- 如果使用 `source activate.sh` 方式，请确保所有阶段在同一个 shell 环境中启动（默认固定目录 `/tmp/vllm_shm`）。
- 目标目录需要至少 16GB 以上可用空间（`/tmp` 当前有 TB 级空间）；建议定期清理 `/tmp/vllm_shm*` 残留（仅在没有相关进程运行时）。

## 注意事项

1. **空间与性能**：目标目录建议至少预留 16GB（最低 8GB）。`/tmp` 在多数容器中位于 overlay 磁盘，功能可用，但性能不如 tmpfs；如果可以使用 root，优先用方案一扩容 `/dev/shm`。如果系统中有其他较大的 tmpfs 目录且可写，可把 `VLLM_SHM_DIR` 指向它。
2. **透明重定向**：加载补丁后，进程内的 `/dev/shm` 访问会被透明重定向到 `VLLM_SHM_DIR`。因此不要在该进程内用 `os.path.exists("/dev/shm/...")` 判断真实 `/dev/shm` 的内容；可以在**未加载补丁的 shell** 中用 `ls -la /dev/shm` 查看真实目录。
3. **作用范围**：只影响通过 `run_vllm.sh` 或 `source activate.sh` 启动的进程及其子进程，不修改 vLLM 源码、系统配置或其他进程。
4. **环境变量继承**：如果 vLLM 通过 `sudo`、`systemd` 或某些守护进程启动，可能会清理 `LD_PRELOAD` / `VLLM_SHM_DIR`，导致补丁不生效。请确保启动命令直接继承当前 shell 环境。
5. **原环境 `LD_PRELOAD` 警告**：如果看到 `ERROR: ld.so: object 'libjemalloc.so.2' from LD_PRELOAD cannot be preloaded`，这是原环境变量中已有项找不到导致的，与本补丁无关；`activate.sh` 会保留并追加原有 `LD_PRELOAD`，不会破坏其他预加载库。
6. **清理**：`run_vllm.sh` 退出会自动清理临时目录；`activate.sh` 使用固定目录，需要手动清理；清理前确认没有 vLLM 进程仍在使用。
7. **停止使用补丁**：新开一个 shell，或执行 `unset LD_PRELOAD VLLM_SHM_DIR VLLM_PATCH_ACTIVE`。

## 常见问题

**Q：启动后仍然报 `/dev/shm` 空间不足？**

依次检查：

```bash
echo "$LD_PRELOAD"          # 应包含 /home/openmind/vllm_patch/vllm_shm_redirect.so
echo "$VLLM_SHM_DIR"        # 应指向有空间且可写的目录
df -h "$VLLM_SHM_DIR"
ls -la /home/openmind/vllm_patch/vllm_shm_redirect.so
```

并运行 `test_redirect.py` 验证。如果 `LD_PRELOAD` 没有包含 `.so`，请使用 `run_vllm.sh` 或重新 `source activate.sh`。

**Q：`/dev/shm` 扩容脚本执行失败？**

容器可能没有 `CAP_SYS_ADMIN` 权限，无法 `remount`。此时使用方案二（LD_PRELOAD）即可；或在启动容器时加 `--shm-size` / 挂载内存 `emptyDir`。

**Q：可以修改 vLLM 源码吗？**

不需要。本补丁完全在系统调用/动态链接层工作，不修改 vLLM 源码。

## 附：AICPU `open so failed` 修复（`fix_aicpu_so.sh`）

**现象**：warmup/推理时报 `errcode:11002, msg:open so failed`，参数为 `soName=libcpu_kernels.so, kernelName=MaskedFill`。

**根因**：当前 CANN `9.3.0.P253` 的 `opp/Ascend/aicpu/` 下只有 `Ascend-aicpu_legacy.tar.gz`，没有 TSD 期望的 `Ascend-aicpu_syskernels.tar.gz`；TSD 日志报 `cannot find aicpu packages`，因此从未把 AICPU 包下发给设备，设备侧 `/usr/lib64/aicpu_kernels/0/aicpu_kernels_device/libcpu_kernels.so` 不存在（设备日志：`So not exist ... currentSoFile=.../libcpu_kernels.so`）。这是**按设备**的状态：某张卡拿到包后，该卡就正常；其他卡仍失败。

**办法**（不修改 vLLM/CANN 安装文件、不需要 sudo）：

```bash
/home/openmind/vllm_patch/fix_aicpu_so.sh              # 自动：修复所有可见设备
/home/openmind/vllm_patch/fix_aicpu_so.sh 0 1          # 只修复指定的逻辑设备
ASCEND_VISIBLE_DEVICES=0-7 /home/openmind/vllm_patch/fix_aicpu_so.sh   # 8 卡
```

卡数自动确定（未传参数时）：优先 `ASCEND_RT_VISIBLE_DEVICES`，其次 `ASCEND_VISIBLE_DEVICES`（支持 `0,1,...,7` 或 `0-7` 范围），都没设置时用 `npu-smi info` 的芯片数；然后修复逻辑设备 `0..N-1`。已正常的设备会先验证并跳过，只对还失败的设备下发包（最多等 3 轮，每轮 20 秒）。

脚本做的事：

1. 把 `opp/Ascend/aicpu/Ascend-aicpu_legacy.tar.gz` 以 `Ascend-aicpu_syskernels.tar.gz` 的名字软链接到临时包目录 `/tmp/aicpu_syskernels_fix`；
2. 设置 `ASCEND_AICPU_PATH` 指向该目录，对每张设备跑一个 `masked_fill_` 触发程序。TSD 发现设备 checkcode 与包不同，就通过 hdc 把包发送到设备（plog 里可见 `SendAICPUPackageSimple ... hdc send file ... success`，目标为设备侧 `/home/HwHiAiUser/hdcd/device0/<pid>_Ascend-aicpu_syskernels.tar.gz`）；发送后进程会卡在 `wait package info response`，用 `timeout 15` 杀掉即可，设备侧会继续自动解压安装 `libcpu_kernels.so`；
3. 等 20 秒后逐卡验证 `masked_fill_` 是否成功（失败会重试，最多 3 轮）。

**注意**：

- 修复是一次性的，`libcpu_kernels.so` 装在设备侧文件系统里，重启 vLLM / 重开 shell 后依然有效，无需每次启动前重跑；
- 之后启动 vLLM **不要**设置 `ASCEND_AICPU_PATH` 指向包目录（保持默认 `/usr/local/Ascend/...`），否则每次启动可能重新触发发送并卡住；
- 如果某张卡仍失败，检查 `~/ascend/log/run/device-<d>/` 与 `~/ascend/log/run/plog/plog-<pid>*` 是否出现 `hdc send file ... success` 和 `RunCpuKernel from so libcpu_kernels.so success`；
- 该办法是用同版本 legacy 包改名作为 syskernels 包下发，属于版本内的非侵入规避；如果后续升级驱动/CANN（带完整 syskernels 包）就不需要了。
