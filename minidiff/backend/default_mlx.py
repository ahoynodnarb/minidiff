from __future__ import annotations

import math
import os
from builtins import bool as py_bool
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

# on M5 GPUs mlx's matmul rounds float32 inputs to float16 unless this is off
# (ml-explore/mlx#3534). must be set before mlx is imported; setdefault so it
# can still be re-enabled from the environment
os.environ.setdefault("MLX_ENABLE_TF32", "0")

import numpy as np
from mlx import core as mx

from minidiff import backend


class mlx_backend(backend.Backend):
    @staticmethod
    def tensor_constructor(*args, **kwargs) -> mx.array:
        return mx.stop_gradient(mx.array(*args, **kwargs))

    tensor_class = mx.array

    # op functions
    absolute = mx.abs
    all = mx.all
    any = mx.any
    argmax = mx.argmax
    argmin = mx.argmin

    @staticmethod
    def argwhere(a: mx.array) -> mx.array:
        flat_indices = mx.repeat(mx.arange(a.size)[:, None], a.ndim, axis=1)
        shape = mx.array(a.shape)
        divisor = a.size // mx.cumprod(shape)
        modulo = divisor * shape
        indices = (flat_indices % modulo) // divisor
        return mx.array([index for index, x in zip(indices, a.flatten()) if x])

    atleast_1d = mx.atleast_1d
    atleast_2d = mx.atleast_2d
    atleast_3d = mx.atleast_3d
    ceil = mx.ceil

    @staticmethod
    def copy(a: mx.array) -> mx.array:
        return mx.array(a)

    cos = mx.cos
    cosh = mx.cosh
    exp = mx.exp

    @staticmethod
    def flatten(a: mx.array, order="C"):
        return a.flatten()

    @staticmethod
    def flip(a: mx.array, axis: int | Sequence[int] | None):
        if axis is None:
            slices = [slice(None, None, -1) for _ in range(a.ndim)]
        elif isinstance(axis, int):
            slices = [
                slice(None, None, -1) if i == axis else slice(None, None, None)
                for i in range(a.ndim)
            ]
        else:
            slices = [
                slice(None, None, -1) if i in axis else slice(None, None, None)
                for i in range(a.ndim)
            ]
        return a[*slices]

    floor = mx.floor
    invert = mx.bitwise_invert
    log = mx.log
    logical_not = mx.logical_not
    max = mx.max
    mean = mx.mean
    min = mx.min
    prod = mx.prod

    @staticmethod
    def ravel(a: mx.array, order="C"):
        return a.flatten()

    sign = mx.sign
    sin = mx.sin
    sinh = mx.sinh
    squeeze = mx.squeeze
    std = mx.std
    sum = mx.sum
    tan = mx.tan
    tanh = mx.tanh
    transpose = mx.transpose

    @staticmethod
    def add(*args, **kwargs):
        return mx.add(*args, **kwargs)

    @staticmethod
    def astype(a: mx.array, dtype: mx.Dtype) -> mx.array:
        return a.astype(dtype)

    broadcast_to = mx.broadcast_to

    @staticmethod
    def dot(a: mx.array, b: mx.array):
        return mx.matmul(a, b.T)

    equal = mx.equal
    expand_dims = mx.expand_dims
    floor_divide = mx.floor_divide

    @staticmethod
    def getitem(a: mx.array, key: Any):
        if isinstance(key, list):
            key = tuple(key)
        return a[key]

    greater = mx.greater
    greater_equal = mx.greater_equal
    less = mx.less
    less_equal = mx.less_equal
    logical_and = mx.logical_and
    logical_or = mx.logical_or
    logical_xor = mx.bitwise_xor
    matmul = mx.matmul
    mod = mx.remainder
    multiply = mx.multiply
    not_equal = mx.not_equal
    power = mx.power

    @staticmethod
    def reshape(*args, order="C", **kwargs) -> mx.array:
        return mx.reshape(*args, **kwargs)

    subtract = mx.subtract
    tensordot = mx.tensordot
    true_divide = mx.divide
    clip = mx.clip
    swapaxes = mx.swapaxes
    where = mx.where

    # tensor functions
    ones_like = mx.ones_like
    ones = mx.ones
    zeros_like = mx.zeros_like
    zeros = mx.zeros

    @staticmethod
    def full_like(a: mx.array, fill_value) -> mx.array:
        return mx.full(a.shape, fill_value)

    full = mx.full

    concatenate = mx.concatenate

    @staticmethod
    def index_add(a: mx.array, indices: mx.array, b: mx.array | None = None):
        a[:] = a.at[indices].add(b)

    @staticmethod
    def isin(element: mx.array, test_elements: mx.array) -> mx.array:
        return mx.array([x in test_elements for x in element])

    @staticmethod
    def unravel_index(indices: mx.array, shape: Sequence[int]) -> mx.array:
        if not isinstance(indices, mx.array):
            indices = mx.array(indices)
        if indices.ndim <= 1:
            indices = mx.atleast_1d(indices)

        if not isinstance(shape, mx.array):
            shape = mx.array(shape)

        if mx.any(indices >= (total_elements := mx.prod(shape))):
            raise ValueError(
                f"index out of bounds for array with size {total_elements}"
            )

        ret = mx.zeros((len(shape), len(indices)))
        running_prod = total_elements
        running_numerator = indices

        for i in mx.arange(len(shape)):
            running_prod = running_prod / shape[i]
            ret[i], running_numerator = mx.divmod(running_numerator, running_prod)

        return ret

    take_along_axis = mx.take_along_axis

    @staticmethod
    def vmap(fun: Callable) -> Callable:
        return mx.vmap(fun)

    @staticmethod
    def put_along_axis(
        array: mx.array, indices: mx.array, values: mx.array, axis: int | None
    ) -> None:
        array[:] = mx.put_along_axis(array, indices, values, axis=axis)

    repeat = mx.repeat
    tile = mx.tile
    arange = mx.arange
    stack = mx.stack
    save = mx.save
    load = mx.load

    @staticmethod
    def choice(
        a: int | mx.array,
        size: int | Sequence[int] | None = None,
        replace: py_bool = True,
        p: mx.array | None = None,
    ) -> mx.array:
        if isinstance(a, int):
            a = mx.arange(a)

        if size is None:
            size = (1,)
        if isinstance(size, int):
            size = (size,)

        if not replace and (out_elems := math.prod(size)) > a.size:
            raise ValueError(
                "Cannot take a larger sample than population when 'replace=False'"
            )

        if p is None:
            p = mx.full(a.shape, 1 / len(a))

        p = mx.where(p > 0, p, 0)

        if (total := mx.sum(p)) != 1:
            p = p / total

        ret = mx.full(size, 0)
        if replace:
            sums = mx.cumsum(p) - p
            sample = mx.random.uniform(0, 1, shape=size)
        else:
            indices = mx.random.permutation(len(a))[:out_elems]
            a = a[indices]
            p = p[indices]
            sums = mx.cumsum(p) - p
            sample = mx.random.uniform(
                sums.reshape(size), mx.ones_like(sums).reshape(size), shape=size
            )

        for i in mx.arange(len(p)):
            s = sums[i]
            v = p[i]
            ret += mx.where(mx.logical_and(s < sample, sample < s + v), a[i], 0)

        return ret

    @staticmethod
    def rand(*dims) -> mx.array:
        return mx.random.uniform(shape=dims)

    @staticmethod
    def randint(
        low: int | Sequence[int],
        high: int | Sequence[int] | None = None,
        size: int | Sequence[int] | None = None,
    ) -> mx.array:
        if not isinstance(low, mx.array):
            low = mx.array(low)
        if not isinstance(high, mx.array):
            high = mx.array(high)
        if size is None:
            size = low.shape
        return mx.random.randint(low, high, shape=size)

    @staticmethod
    def randn(*dims: int) -> mx.array:
        return mx.random.normal(dims)

    @staticmethod
    def binomial(n: int, p: float, size: int | tuple[int, ...] | None) -> mx.array:
        if size is None:
            return mx.sum(mx.random.uniform(shape=(n,)) < p)
        if isinstance(size, int):
            size = (size,)
        trials = mx.random.uniform(shape=(n, *size))
        return mx.sum(trials < p, axis=0)

    permutation = mx.random.permutation

    @staticmethod
    def shuffle(a: mx.array) -> mx.array:
        indices = mx.random.permutation(len(a))
        a[:] = a[indices]

    split = mx.split

    # tensor properties
    @staticmethod
    def tensor_shape(data: mx.array) -> tuple[int, ...]:
        return data.shape

    @staticmethod
    def tensor_size(data: mx.array) -> int:
        return data.size

    @staticmethod
    def tensor_ndim(data: mx.array) -> int:
        return data.ndim

    @staticmethod
    def tensor_dtype(data: mx.array) -> mx.Dtype:
        return data.dtype

    @staticmethod
    def tensor_item(data: mx.array) -> Any:
        return data.item()

    @staticmethod
    def repr(data: mx.array) -> str:
        return data.__repr__()

    @staticmethod
    def len(data: mx.array) -> int:
        return data.__len__()

    @staticmethod
    def array_interface(data: mx.array) -> dict[str, Any]:
        return data.__array_interface__

    @staticmethod
    def array(
        data: mx.array,
        dtype: mx.Dtype | None = None,
        copy: py_bool | None = None,
    ) -> mx.array:
        if dtype is not None and dtype != data.dtype:
            if not copy:
                raise ValueError("attempted cast, but copies are not permitted")
            return np.array(data, dtype=dtype)
        return np.array(data)

    # dtypes
    dtype = mx.Dtype
    float64 = mx.float64
    float32 = mx.float32
    float16 = mx.float16
    uint64 = mx.uint64
    uint32 = mx.uint32
    uint16 = mx.uint16
    uint8 = mx.uint8
    int64 = mx.int64
    int32 = mx.int32
    int16 = mx.int16
    int8 = mx.int8
    bool = mx.bool_

    nan = mx.nan

    @staticmethod
    def as_numpy(a: mx.array) -> np.array:
        return np.array(a)

    name = "mlx"
