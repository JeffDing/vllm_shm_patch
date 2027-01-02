#!/usr/bin/env python3
"""NPU 运行时兼容补丁：把 CUDA-only 第三方库的 CUDA 调用重定向到 Ascend NPU。

背景:
    MiniCPM-o 5.5 duplex 流式 TTS 的 CausalVocoder 依赖第三方 stepaudio2 包,
    该包内 28 处硬编码 `.cuda()` / `device='cuda'` / `torch.amp.autocast("cuda")`,
    在 Ascend NPU + torch(CPU 构建) 环境下构造 Token2wav 时即抛
    "AssertionError: Torch not compiled with CUDA enabled"。
    本补丁不改任何项目源码, 在解释器启动时做运行时重定向。

注入方式:
    PYTHONPATH=/home/openmind/vllm_patch <命令>
    Python 启动时 site.py 会自动 import 本文件(spawn 子进程继承 PYTHONPATH 同样生效)。

安全护栏:
    - 仅当 torch.cuda 不可用且 torch_npu 可用时才安装; 真 CUDA / 纯 CPU 环境完全 no-op。
    - 设置环境变量 VLLM_NPU_COMPAT=0 可强制禁用。
    - 只重定向 device 语义, 不改任何计算逻辑; 显式指定 cpu/npu 的代码不受影响。

实现要点(踩坑记录):
    PyTorch 的 `with torch.device("npu")` 通过 TorchFunctionMode(DeviceContext)
    实现, 其 __torch_function__ 用 `func in _device_constructors()` 身份检查拦截
    torch.empty/ones/zeros 等原始函数并注入默认 device。若直接把工厂函数替换成
    Python wrapper, 身份检查失败 → 注入被绕过 → `with torch.device("npu")` 上下文
    里创建的张量全部落在 CPU(vllm 的 RMSNorm.weight 即由此留在 CPU, 触发
    "gamma is on cpu")。因此工厂 wrapper 必须自己复现 DeviceContext 的注入逻辑:
    读取 torch.utils._device.CURRENT_DEVICE, 对缺失/None 的 device kwarg 注入。
    `torch.zeros_like` 等 *_like 系列 DeviceContext 故意不注入(跟随输入张量),
    这里保持一致(inject_default=False)。
"""

import functools
import sys


def _log(msg: str) -> None:
    print(f"[npu_compat] {msg}", file=sys.stderr, flush=True)


def _install_npu_compat() -> None:
    if sys.modules.get("_vllm_npu_compat_installed"):
        return

    import os

    if os.environ.get("VLLM_NPU_COMPAT", "1") == "0":
        return

    try:
        import torch
    except Exception:
        return

    if torch.cuda.is_available():
        return  # 真 CUDA 环境, 不干预

    try:
        import torch_npu  # noqa: F401
    except Exception:
        return

    if not getattr(torch.npu, "is_available", lambda: False)():
        return

    # DeviceContext(torch.utils._device) 的模块级当前 device; `with torch.device(d)`
    # 进入时被置为 d, 退出时恢复。包装后的工厂函数靠它恢复默认 device 注入。
    try:
        import torch.utils._device as _device_mod
    except Exception:
        _device_mod = None

    _MISSING = object()

    def _map_device(device):
        """把 cuda / cuda:N / torch.device('cuda'...) 映射为对应 npu 设备。

        None 表示"未指定", 原样返回(语义交还给被包装的原始函数), 不做映射。
        """
        if device is None:
            return None
        if isinstance(device, str):
            if device == "cuda":
                return "npu"
            if device.startswith("cuda:"):
                return "npu:" + device.split(":", 1)[1]
            return device
        if isinstance(device, torch.device):
            if device.type == "cuda":
                return torch.device("npu") if device.index is None else torch.device("npu", device.index)
            return device
        return device

    # ---- 1. Tensor.cuda(...) -> Tensor.to('npu') ----
    # .cuda() 无参的原始语义是"移到当前 CUDA 设备", 映射为 npu。
    def _tensor_cuda(self, device=None, non_blocking=False, memory_format=None):
        if device is None:
            device = "npu"
        else:
            device = _map_device(device)
        return self.to(device, non_blocking=non_blocking)

    torch.Tensor.cuda = _tensor_cuda

    # ---- 2. nn.Module.cuda(...) -> Module.to('npu') ----
    def _module_cuda(self, device=None):
        if device is None:
            device = "npu"
        else:
            device = _map_device(device)
        return self.to(device)

    torch.nn.Module.cuda = _module_cuda

    # ---- 2b. Tensor.to / Module.to: device 为 cuda 时映射为 npu ----
    # 覆盖 `model.to(torch.device('cuda', i))` 这类把 cuda device 对象
    # 直接传给 to() 的用法(2.0.2 版 Token2wav 的 load_causal_vocoder 如此)。
    def _map_to_args(args, kwargs):
        args = list(args)
        if args:
            args[0] = _map_device(args[0])  # 首参可能是 device 或 dtype, _map_device 对非设备值原样返回
        if "device" in kwargs:
            kwargs["device"] = _map_device(kwargs["device"])
        return args, kwargs

    _orig_tensor_to = torch.Tensor.to

    def _tensor_to(self, *args, **kwargs):
        args, kwargs = _map_to_args(args, kwargs)
        return _orig_tensor_to(self, *args, **kwargs)

    torch.Tensor.to = _tensor_to

    _orig_module_to = torch.nn.Module.to

    def _module_to(self, *args, **kwargs):
        args, kwargs = _map_to_args(args, kwargs)
        return _orig_module_to(self, *args, **kwargs)

    torch.nn.Module.to = _module_to

    # ---- 3. torch.<factory>(..., device='cuda') -> device='npu' ----
    # 同时必须复现 DeviceContext 的默认 device 注入(见模块 docstring)。
    # _device_constructors 是 PyTorch 官方维护的"会注入默认 device 的构造器"集合,
    # 直接用它判断, 与原生行为精确对齐。
    try:
        from torch.utils._device import _device_constructors as _orig_constructors
        _orig_ctor_set = set(_orig_constructors())
    except Exception:
        _orig_ctor_set = set()

    def _ctx_default_device():
        if _device_mod is None:
            return None
        return getattr(_device_mod, "CURRENT_DEVICE", None)

    def _wrap_factory(fn):
        inject_default = fn in _orig_ctor_set

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            dev = kwargs.get("device", _MISSING)
            if dev is _MISSING or dev is None:
                # 与 DeviceContext.__torch_function__ 一致: 未指定 device 时
                # 注入 `with torch.device(...)` 上下文里的默认 device。
                if inject_default:
                    ctx = _ctx_default_device()
                    if ctx is not None:
                        kwargs["device"] = ctx
                    elif dev is not _MISSING:
                        kwargs["device"] = None
            else:
                kwargs["device"] = _map_device(dev)
            return fn(*args, **kwargs)

        return wrapper

    # 与 _device_constructors 对齐的构造器(会注入默认 device)。
    _CTOR_NAMES = (
        "tensor", "as_tensor", "asarray", "scalar_tensor",
        "empty", "empty_permuted", "empty_strided", "empty_quantized",
        "zeros", "ones", "full", "arange", "linspace", "logspace",
        "eye", "rand", "randn", "randint", "randperm", "range",
        "bartlett_window", "blackman_window", "hamming_window",
        "hann_window", "kaiser_window",
        "sparse_coo_tensor", "sparse_compressed_tensor", "sparse_csr_tensor",
        "sparse_csc_tensor", "sparse_bsr_tensor", "sparse_bsc_tensor",
        "tril_indices", "triu_indices",
    )
    # *_like 系列: DeviceContext 故意不注入(默认跟随输入张量的 device), 保持一致。
    _LIKE_NAMES = (
        "zeros_like", "ones_like", "empty_like", "full_like",
        "randn_like", "randint_like",
    )

    for _name in _CTOR_NAMES + _LIKE_NAMES:
        _fn = getattr(torch, _name, None)
        if callable(_fn) and not getattr(_fn, "_npu_compat_wrapped", False):
            _wrapped = _wrap_factory(_fn)
            _wrapped._npu_compat_wrapped = True
            setattr(torch, _name, _wrapped)

    # torch.fft.fftfreq / rfftfreq / nested.nested_tensor 也在官方集合里, 单独补齐。
    for _sub, _names in ((getattr(torch, "fft", None), ("fftfreq", "rfftfreq")),
                         (getattr(torch, "nested", None), ("nested_tensor",))):
        if _sub is None:
            continue
        for _name in _names:
            _fn = getattr(_sub, _name, None)
            if callable(_fn) and not getattr(_fn, "_npu_compat_wrapped", False):
                _wrapped = _wrap_factory(_fn)
                _wrapped._npu_compat_wrapped = True
                setattr(_sub, _name, _wrapped)

    # ---- 4. torch.amp.autocast("cuda", ...) -> autocast("npu", ...) ----
    _OrigAutocast = torch.amp.autocast

    class _NpuAutocast:
        def __init__(self, device="cuda", *args, **kwargs):
            if isinstance(device, str) and device == "cuda":
                device = "npu"
            elif isinstance(device, torch.device) and device.type == "cuda":
                device = torch.device("npu") if device.index is None else torch.device("npu", device.index)
            self._cm = _OrigAutocast(device, *args, **kwargs)

        def __enter__(self):
            return self._cm.__enter__()

        def __exit__(self, *exc):
            return self._cm.__exit__(*exc)

        def __call__(self, fn):  # 支持装饰器用法
            return self._cm.__call__(fn)

    torch.amp.autocast = _NpuAutocast
    if getattr(torch, "autocast", None) is _OrigAutocast:
        torch.autocast = _NpuAutocast

    # ---- 5. 防御: torch.cuda 设备管理函数 -> torch.npu 对应 ----
    # 2.0.2 版 Token2wav 的 __init__ 会调用 torch.cuda.current_device()。
    try:
        if hasattr(torch.npu, "manual_seed_all"):
            torch.cuda.manual_seed_all = torch.npu.manual_seed_all
        if hasattr(torch.npu, "manual_seed"):
            torch.cuda.manual_seed = torch.npu.manual_seed
        if hasattr(torch.npu, "current_device"):
            torch.cuda.current_device = torch.npu.current_device
        if hasattr(torch.npu, "set_device"):
            torch.cuda.set_device = torch.npu.set_device
        if hasattr(torch.npu, "synchronize"):
            torch.cuda.synchronize = torch.npu.synchronize
        if hasattr(torch.npu, "empty_cache"):
            torch.cuda.empty_cache = torch.npu.empty_cache
    except Exception:
        pass

    # ---- 6. torchaudio.load: torchcodec 后端(CUDA 构建)在 NPU 机器上不可用 ----
    # torchaudio 2.13 的 load 直接绑定 torchcodec.AudioDecoder, 而 torchcodec 的
    # libtorchcodec_image.so 依赖 libnvrtc.so.13(CUDA NVRTC), 在 Ascend 机器上
    # dlopen 失败, 导致 s3tokenizer.load_audio → torchaudio.load 崩溃
    # (stepaudio2 的 set_stream_cache/_prepare_prompt 加载参考音频时触发)。
    # 仅当 torchcodec 实际不可用时, 用 soundfile 提供同签名替代实现。
    try:
        import torchaudio  # noqa: F401

        try:
            import torchcodec.decoders  # noqa: F401

            _torchcodec_ok = True
        except Exception:
            _torchcodec_ok = False

        if not _torchcodec_ok:
            try:
                import soundfile as _sf
            except Exception:
                _sf = None

            if _sf is not None:

                def _torchaudio_load(
                    uri,
                    frame_offset=0,
                    num_frames=-1,
                    normalize=True,
                    channels_first=True,
                    format=None,
                    buffer_size=4096,
                    backend=None,
                ):
                    import numpy as np

                    data, sr = _sf.read(
                        uri,
                        dtype="float32",
                        always_2d=True,
                        start=int(frame_offset),
                        stop=None if num_frames is None or num_frames < 0 else int(frame_offset + num_frames),
                    )
                    tensor = torch.from_numpy(np.ascontiguousarray(data))  # [time, channel]
                    if channels_first:
                        tensor = tensor.transpose(0, 1).contiguous()  # [channel, time]
                    return tensor, int(sr)

                torchaudio.load = _torchaudio_load
                _log("torchaudio.load 已切换到 soundfile 后端 (torchcodec 不可用)。")
    except Exception:
        pass

    sys.modules["_vllm_npu_compat_installed"] = True
    _log("已启用 CUDA->NPU 运行时重定向 (Tensor.cuda/Module.cuda/工厂函数 device/autocast, 含 device 上下文注入兼容)。")


_install_npu_compat()
