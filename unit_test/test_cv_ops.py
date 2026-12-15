from __future__ import annotations

"""CV 算子单测：Larger / LargerEqual / Less / LessEqual / NotEqual / Mul / MeanStdev / Split2 / Split3 / Split4

为什么用 ctypes：
    op/cv/ 是独立交付库 mcoplib_cv（C++），没有 pybind/TORCH_LIBRARY 入口，
    Python 里 import 不到这些算子，因此直接加载 .so 并调用其导出符号。

被测库怎么找（按顺序）：
    1. 环境变量 MCOPLIB_CV_LIB=<libmcoplib_cv.so 的绝对路径>
    2. <repo>/op/cv/build/libmcoplib_cv.so
    3. <repo>/build/**/libmcoplib_cv.so
    4. /opt/maca-ai/mcoplib/lib/libmcoplib_cv.so   （deb 安装位置）
    都找不到时整个文件 skip —— 未构建 CV 库属于环境问题，不算功能失败。

运行示例：
    # 1) 先构建 CV 库（容器里 nvcc 是 mock，必须用 mxcc）
    source <repo>/env.sh /opt/maca
    mxcc -shared -fPIC -O3 -std=c++17 \
        -I <repo>/op/cv/include -I /opt/maca/tools/cu-bridge/include \
        <repo>/op/cv/csrc/arithm.cu <repo>/op/cv/csrc/split.cu \
        <repo>/op/cv/csrc/meanstdev.cu -o /tmp/libmcoplib_cv.so

    # 2) 指定库并跑单测
    MCOPLIB_CV_LIB=/tmp/libmcoplib_cv.so python3 -m pytest unit_test/test_cv_ops.py -v
"""

import ctypes
import glob
import os
import shutil
import subprocess

import numpy as np
import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------- #
# 加载被测库
# --------------------------------------------------------------------------- #
def _find_lib() -> str | None:
    env = os.environ.get("MCOPLIB_CV_LIB")
    if env:
        return env if os.path.isfile(env) else None
    cands = [os.path.join(_REPO, "op/cv/build/libmcoplib_cv.so")]
    cands += glob.glob(os.path.join(_REPO, "build/**/libmcoplib_cv.so"), recursive=True)
    cands += glob.glob(os.path.join(_REPO, "**/libmcoplib_cv.so"), recursive=True)
    cands.append("/opt/maca-ai/mcoplib/lib/libmcoplib_cv.so")
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


_LIB_PATH = _find_lib()
if _LIB_PATH is None:
    pytest.skip(
        "找不到 libmcoplib_cv.so；op/cv 是独立库，需先构建，"
        "或用环境变量 MCOPLIB_CV_LIB 指定路径",
        allow_module_level=True,
    )

_LIB = ctypes.CDLL(_LIB_PATH)


def _symbol_map():
    """把 .so 的导出符号按『反修饰后的名字』建索引（ctypes 需要修饰名）。"""
    if not shutil.which("nm"):
        pytest.skip("缺少 nm，无法解析 C++ 符号", allow_module_level=True)
    raw = subprocess.run(["nm", "-D", "--defined-only", _LIB_PATH],
                         capture_output=True, text=True).stdout
    rows = [ln.split() for ln in raw.splitlines() if len(ln.split()) == 3]
    mangled = [r[2] for r in rows]
    demangled = subprocess.run(["c++filt"], input="\n".join(mangled),
                               capture_output=True, text=True).stdout.splitlines()
    out = {}
    for m, d in zip(mangled, demangled):
        base = d.split("(")[0].strip()
        if base.startswith("void "):
            base = base[5:]
        out[base] = m
    return out


_SYMS = _symbol_map()
_DEV = os.environ.get("CV_TEST_DEVICE") or ("cuda:%d" % torch.cuda.current_device())


def _call(name: str, *args):
    """按反修饰名调用导出函数；张量参数自动取 data_ptr()。"""
    if name not in _SYMS:
        pytest.skip(f"{_LIB_PATH} 里没有符号 {name}")
    fn = getattr(_LIB, _SYMS[name])
    fn.restype = None
    fn(*[ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else a for a in args])


def _t(x: np.ndarray):
    return torch.from_numpy(np.ascontiguousarray(x)).to(_DEV)


# --------------------------------------------------------------------------- #
# 1. 五个比较算子：逐元素输出 0/1，必须与 CPU 结果完全一致
# --------------------------------------------------------------------------- #
_CMP_OPS = {
    "LargerEqualOp": (lambda a, b: a >= b, "LargerEqualOp<unsigned char>"),
    "LargerOp": (lambda a, b: a > b, "LargerOp<unsigned char>"),
    "LessEqualOp": (lambda a, b: a <= b, "LessEqualOp<unsigned char>"),
    "LessOp": (lambda a, b: a < b, "LessOp<unsigned char>"),
    "NotEqualOp": (lambda a, b: a != b, "NotEqualOp<unsigned char>"),
}
_CMP_SHAPES = [(1, 1), (15, 1), (16, 1), (17, 3), (64, 64), (512, 1), (513, 3), (1000, 10)]


@pytest.mark.parametrize("shape", _CMP_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("op", list(_CMP_OPS))
def test_comparison_ops(op, shape):
    """比较算子：任何一个元素没写或写错都算失败（覆盖率敏感）。

    历史缺陷：kernel 向量主体里 copy 的参数顺序反了，导致除最后一小段(N 个元素)外
    全部没有写回，输出保持调用方缓冲区的旧值。用哨兵 0xAA 可以直接抓到"没写"。
    """
    w, h = shape
    ref, sym = _CMP_OPS[op]
    rng = np.random.default_rng(0)
    a = rng.integers(0, 251, size=(h, w), dtype=np.uint8)
    b = rng.integers(0, 251, size=(h, w), dtype=np.uint8)
    exp = ref(a, b).astype(np.uint8)

    ta, tb = _t(a), _t(b)
    out = torch.full((h, w), 0xAA, dtype=torch.uint8, device=_DEV)
    _call(sym, ta, tb, out, w, h, w, None)
    torch.cuda.synchronize()

    got = out.cpu().numpy()
    unwritten = int((got == 0xAA).sum()) - int((exp == 0xAA).sum())
    assert unwritten == 0, f"{op} {w}x{h}: {unwritten}/{got.size} 个元素没有被写入（仍是哨兵 0xAA）"
    np.testing.assert_array_equal(got, exp, err_msg=f"{op} {w}x{h} 输出与 CPU 结果不一致")


# --------------------------------------------------------------------------- #
# 2. MulOp：逐像素相乘再乘 scale，输出按目标类型饱和
# --------------------------------------------------------------------------- #
_MUL_CASES = [
    # (符号, numpy输出类型, torch输出类型, 哨兵)
    ("MulOp<unsigned char, float, int>", np.int32, torch.int32, -1234567),
    ("MulOp<unsigned char, float, unsigned char>", np.uint8, torch.uint8, 0xAA),
]


@pytest.mark.parametrize("scale", [1.0, 2.0, 0.5])
@pytest.mark.parametrize("case", _MUL_CASES, ids=lambda c: c[0].split(",")[-1].strip(" >"))
def test_mul_op_scale(case, scale):
    """MulOp：scale 必须真的参与运算。

    历史缺陷：①MulScale 的成员 scale 从未赋值；②kernel 的 functor 参数是引用，
    设备端去解引用主机地址 → scale≠1 时设备 ATF/ATU 故障；
    ③窄整型转换被注释成 return 0 → uchar 输出恒 0；④向量主体没写回。
    """
    sym, np_dt, torch_dt, sentinel = case
    w = h = 64
    rng = np.random.default_rng(3)
    a = rng.integers(0, 13, size=(h, w), dtype=np.uint8)
    b = rng.integers(1, 6, size=(h, w), dtype=np.uint8)
    exact = np.rint(scale * a.astype(np.float64) * b.astype(np.float64))
    if np_dt is np.uint8:
        exp = np.clip(exact, 0, 255).astype(np.uint8)
    else:
        exp = np.clip(exact, -2 ** 31, 2 ** 31 - 1).astype(np.int32)

    ta, tb = _t(a), _t(b)
    out = torch.full((h, w), sentinel, dtype=torch_dt, device=_DEV)
    _call(sym, ta, tb, out, ctypes.c_double(scale), w, h, w, None)
    torch.cuda.synchronize()

    got = out.cpu().numpy()
    np.testing.assert_array_equal(got, exp, err_msg=f"{sym} scale={scale} 输出不正确")


def test_mul_op_int32_saturate():
    """int32 溢出必须饱和到 INT32_MAX，而不是二进制回绕成正/负错值。

    历史缺陷：a*b 先在 32 位里算，溢出后回绕（-1e6 * -1e6 → -727379968）。
    """
    w = h = 1
    a = np.array([[-1000000]], np.int32)
    b = np.array([[-1000000]], np.int32)
    out = torch.full((h, w), -1234567, dtype=torch.int32, device=_DEV)
    _call("MulOp<int, float, int>", _t(a), _t(b), out, ctypes.c_double(1.0), w, h, w, None)
    torch.cuda.synchronize()
    assert int(out.cpu().item()) == 2 ** 31 - 1, "int32 乘法溢出没有饱和到 INT32_MAX"


# --------------------------------------------------------------------------- #
# 3. MeanStdevOp：均值 + 第二输出
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("prefill", [0.0, 100.0])
@pytest.mark.parametrize("shape", [(64, 64), (37, 5), (1000, 3)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_mean_stdev_mean(shape, prefill):
    """均值必须等于 CPU 结果。

    历史缺陷：①warp 前缀和之后取的是 lane0 的私有部分和，只统计了 1/64 的元素；
    ②输出走 atomicAdd 却没清零，调用方缓冲区的旧值会被累加进去。
    """
    w, h = shape
    x = np.arange(w * h, dtype=np.float32).reshape(h, w)
    mean = torch.full((1,), prefill, dtype=torch.float32, device=_DEV)
    second = torch.full((1,), prefill, dtype=torch.float32, device=_DEV)
    _call("MeanStdevOp<float, float>", _t(x), mean, second, w, h, w, None)
    torch.cuda.synchronize()
    got = float(mean.item())
    exp = float(x.mean())
    assert abs(got - exp) <= max(1e-3, abs(exp) * 1e-5), f"{w}x{h}: 均值 {got} != {exp}"


@pytest.mark.parametrize("shape", [(64, 64), (37, 5)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_mean_stdev_second_moment(shape):
    """第二输出应为**标准差**（按 docs/mcoplib算子说明书.md 的公式 σ=√(Σ(x-μ)²/WH)）。

    历史缺陷：实现只累加到方差，没有开方（1398101 而不是 1182.41）。
    """
    w, h = shape
    x = np.arange(w * h, dtype=np.float32).reshape(h, w)
    mean = torch.zeros(1, dtype=torch.float32, device=_DEV)
    second = torch.zeros(1, dtype=torch.float32, device=_DEV)
    _call("MeanStdevOp<float, float>", _t(x), mean, second, w, h, w, None)
    torch.cuda.synchronize()
    got = float(second.item())
    exp = float(x.std())
    assert abs(got - exp) <= max(1e-3, abs(exp) * 1e-5), f"{w}x{h}: {got} != 标准差 {exp}"


# --------------------------------------------------------------------------- #
# 4. Split2 / Split3 / Split4：交错通道拆分成 N 张
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shape", [(1, 1), (17, 3), (512, 1), (513, 3), (1000, 10)],
                         ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("nout", [2, 3, 4])
def test_split_ops(nout, shape):
    """Split：每个像素都要拆到 N 个输出里。

    历史缺陷：grid 按"每线程 N 个像素"计算，而 kernel 实际每线程 1 个像素，
    导致只处理了 1/N 的像素，其余保持旧值。
    """
    w, h = shape
    istride = nout * w
    inp = (np.arange(istride * h) % 200).astype(np.uint8).reshape(h, istride)
    exp = [inp[:, k::nout][:, :w].copy() for k in range(nout)]

    ti = _t(inp)
    outs = [torch.full((h, w), 0xAA, dtype=torch.uint8, device=_DEV) for _ in range(nout)]
    _call(f"Split{nout}Op<unsigned char>", ti, *outs, w, h, istride, w, None)
    torch.cuda.synchronize()

    for k, (o, e) in enumerate(zip(outs, exp)):
        got = o.cpu().numpy()
        np.testing.assert_array_equal(got, e, err_msg=f"Split{nout}Op {w}x{h} 第 {k} 个输出不正确")


@pytest.mark.parametrize("nout", [2, 4])
def test_split_unaligned_input_stride(nout):
    """input_stride 不对齐时不能崩。

    历史缺陷：copy<2/4*sizeof(T)> 生成有对齐要求的向量读，奇数 stride 下
    uchar/ushort 会触发设备内存越界（ATU fault），整个进程挂掉。
    """
    w, h = 17, 5
    istride = nout * w + 1          # 故意不对齐
    inp = (np.arange(istride * h) % 200).astype(np.uint8).reshape(h, istride)
    exp = [inp[:, k::nout][:, :w].copy() for k in range(nout)]

    ti = _t(inp)
    outs = [torch.full((h, w), 0xAA, dtype=torch.uint8, device=_DEV) for _ in range(nout)]
    _call(f"Split{nout}Op<unsigned char>", ti, *outs, w, h, istride, w, None)
    torch.cuda.synchronize()

    for k, (o, e) in enumerate(zip(outs, exp)):
        np.testing.assert_array_equal(o.cpu().numpy(), e,
                                      err_msg=f"Split{nout}Op 奇数 stride 下第 {k} 个输出不正确")
