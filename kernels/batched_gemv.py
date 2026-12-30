"""Standalone T4 launchers. No compiler subprocess, torch extension, or extra packages."""
from __future__ import annotations

import ctypes as C
from pathlib import Path
import sys
import time

SOURCE = Path(__file__).with_suffix(".cu")
BATCHES = range(2, 9)
# (input features, output features, has bias) -> (kernel, outputs per block)
SHAPES = {
    (1536, 1536, True): ("q_o_mlp", 8),
    (1536, 1536, False): ("q_o_mlp", 8),
    (1536, 8960, False): ("q_o_mlp", 8),
    (1536, 256, True): ("kv", 4),
    (8960, 1536, False): ("down", 4),
    (1536, 151936, False): ("head", 16),
}


def entry_points():
    """Instantiate short C names for the CUDA driver. The host test uses these same wrappers."""
    for b in BATCHES:
        for kind, impl in (("q_o_mlp", f"gemv2t<{b}>"), ("kv", f"gemvx<{b},1536,32>"),
                           ("down", f"gemvx<{b},8960,32>"), ("head", f"gemvx<{b},1536,8>")):
            name = f"{kind}_b{b}"
            yield name, f'''
extern "C" __global__ void {name}(const HalfBits* w, const HalfBits* bias, Rows<{b}> rows) {{
    {impl}(w, bias, rows);
}}
'''


def source():
    return SOURCE.read_text() + "".join(code for _, code in entry_points())


def _nvrtc():
    # PyTorch's CUDA 12 pip wheel supplies NVRTC even in the absence of nvcc.
    paths = [p for root in sys.path for p in Path(root).glob("nvidia/cuda_nvrtc/lib/libnvrtc.so.12*")]
    errors = []
    for lib in [*paths, "libnvrtc.so.12"]:
        try:
            return C.CDLL(str(lib))
        except OSError as e:
            errors.append(str(e))
    raise RuntimeError(f"Could not open the CUDA 12 runtime compiler: {errors}")


def _compile(info):
    lib = _nvrtc()
    lib.nvrtcGetErrorString.restype = C.c_char_p

    def check(code):
        if code:
            raise RuntimeError(lib.nvrtcGetErrorString(code).decode())

    major, minor = C.c_int(), C.c_int()
    check(lib.nvrtcVersion(C.byref(major), C.byref(minor)))
    info["nvrtc"] = f"{major.value}.{minor.value}"
    opts = ["--gpu-architecture=sm_75", "--std=c++17", "--ftz=false", "--fmad=false"]
    info["options"] = opts
    flags = (C.c_char_p * len(opts))(*(o.encode() for o in opts))
    program = C.c_void_p()
    check(lib.nvrtcCreateProgram(C.byref(program), source().encode(), b"batched_gemv.cu", 0, None, None))
    try:
        status = lib.nvrtcCompileProgram(program, len(opts), flags)
        size = C.c_size_t()
        check(lib.nvrtcGetProgramLogSize(program, C.byref(size)))
        log = C.create_string_buffer(size.value)
        check(lib.nvrtcGetProgramLog(program, log))
        info["log"] = log.value.decode(errors="replace")
        if status:
            print(info["log"])
            check(status)
        check(lib.nvrtcGetCUBINSize(program, C.byref(size)))
        image = C.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(program, image))
        return image
    finally:
        lib.nvrtcDestroyProgram(C.byref(program))


class BatchedGEMV:
    """One loaded module, kept alive through all graph replays on the kit's sole T4."""

    def __init__(self, info):
        import torch

        if torch.cuda.get_device_capability() != (7, 5):
            raise RuntimeError("This prototype targets the kit T4 (sm_75).")
        self.torch = torch
        self.device = torch.cuda.current_device()
        torch.empty(1, device="cuda")  # establish the PyTorch primary context
        self.driver = C.CDLL("libcuda.so.1")
        self.module = C.c_void_p()
        self.functions = {}
        start = time.perf_counter()
        image = _compile(info)
        self._check(self.driver.cuModuleLoadData(C.byref(self.module), image))
        resources = info["resources"] = {}
        for name, _ in entry_points():
            fn = C.c_void_p()
            self._check(self.driver.cuModuleGetFunction(C.byref(fn), self.module, name.encode()))
            self.functions[name] = fn
            resources[name] = {}
            for label, attr in (("registers", 4), ("local_bytes", 3), ("shared_bytes", 1)):
                value = C.c_int()
                self._check(self.driver.cuFuncGetAttribute(C.byref(value), attr, fn))
                resources[name][label] = value.value
        info["compile_load_s"] = time.perf_counter() - start

    def _check(self, status):
        if status:
            detail = C.c_char_p()
            self.driver.cuGetErrorString(status, C.byref(detail))
            raise RuntimeError(f"CUDA driver error {status}: {detail.value!r}")

    def linear(self, module, xs, ys):
        """xs and ys are lists of distinct row views, each [1,1,features]. Writes ys in place."""
        torch = self.torch
        b = len(xs)
        if not 1 <= b <= 8 or b != len(ys) or torch.cuda.current_device() != self.device:
            raise ValueError("Expected 1..8 input/output pairs on the current T4")
        w, bias = module.weight, module.bias
        n, k = w.shape
        kind, width = SHAPES[k, n, bias is not None]
        if (any(x.shape != (1, 1, k) for x in xs) or any(y.shape != (1, 1, n) for y in ys)
                or (bias is not None and bias.shape != (n,))):
            raise ValueError("Unexpected activation, output or bias shape")
        tensors = [*xs, *ys, w] + ([] if bias is None else [bias])
        if any(t.dtype != torch.float16 or t.device.type != "cuda" or t.device.index != self.device
               or not t.is_contiguous() for t in tensors):
            raise ValueError("Only contiguous FP16 tensors on the current T4 are supported")
        if b == 1:
            ys[0].copy_(module(xs[0]))
            return
        # CUDA copies the three arguments by value. The captured graph points at
        # the static device tensors, never at this short-lived CPU address array.
        weight, offset = C.c_void_p(w.data_ptr()), C.c_void_p(bias.data_ptr() if bias is not None else 0)
        rows = (C.c_void_p * (2*b))(*(t.data_ptr() for t in (*xs, *ys)))
        params = (C.c_void_p * 3)(C.addressof(weight), C.addressof(offset), C.addressof(rows))
        stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
        fn = self.functions[f"{kind}_b{b}"]
        self._check(self.driver.cuLaunchKernel(fn, n // width, 1, 1, 128, 1, 1, 0, stream, params, None))
