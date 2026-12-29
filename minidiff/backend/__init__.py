from __future__ import annotations

import importlib
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from builtins import bool as py_bool
    from typing import Any, Callable, List, Sequence, Tuple

    import numpy as np

    import minidiff.typing as mdt

cupy = "minidiff.backend.default_cupy"
mlx = "minidiff.backend.default_mlx"
numpy = "minidiff.backend.default_numpy"

_DEFAULT_BACKENDS = [cupy, mlx, numpy]


class minidiff_backend_proxy:
    _instance: Backend = None

    def __getattr__(self, name):
        return getattr(self._instance, name)

    def __repr__(self):
        return self._instance.name


current_backend: Backend = minidiff_backend_proxy()


def _get_module_backend(module: ModuleType | str) -> Backend | None:
    if isinstance(module, ModuleType):
        module_dict = module.__dict__
    else:
        module_dict = importlib.import_module(module).__dict__

    for obj in module_dict.values():
        if isinstance(obj, Backend):
            return obj

    return None


def set_backend(backend: Backend | ModuleType | str, silent=False):
    if not isinstance(backend, Backend):
        backend = _get_module_backend(backend)

    # we have to update the existing current_backend so that all instances of current_backend
    # including those copied from `from minidiff.backend import current_backend` are updated
    current_backend._instance = backend

    if not silent:
        print(f"Using {backend} as backend")


def _attempt_backend_import():
    if current_backend._instance is not None:
        return

    for module_name in _DEFAULT_BACKENDS:
        try:
            set_backend(module_name, silent=True)
            return
        except:
            continue

    raise Exception("could not find a suitable backend")


@runtime_checkable
class Backend(Protocol):
    tensor_class: mdt.BackendTensor

    def tensor_constructor(*args, **kwargs) -> Backend.mdt.BackendTensor: ...

    def absolute(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def abs(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def all(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def any(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def argmax(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def argmin(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def argwhere(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def atleast_1d(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def atleast_2d(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def atleast_3d(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def ceil(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def copy(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def cos(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def cosh(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def exp(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def flatten(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def flip(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def floor(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def invert(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def log(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def logical_not(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def max(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def mean(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def min(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def prod(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def ravel(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def sign(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def sin(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def sinh(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def sqrt(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def square(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def squeeze(
        x: mdt.BackendTensor, axis: int | Sequence[int] | None = None
    ) -> mdt.BackendTensor: ...

    def std(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def sum(
        x: mdt.BackendTensor,
        axis: int | Sequence[int] | None = None,
        keepdims: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def tan(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def tanh(x: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def transpose(
        x: mdt.BackendTensor, axes: Sequence[int] | None = None
    ) -> mdt.BackendTensor: ...

    def add(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def astype(x: mdt.BackendTensor, type: mdt.dtype) -> mdt.BackendTensor: ...

    def broadcast_to(
        x: mdt.BackendTensor, shape: Sequence[int]
    ) -> mdt.BackendTensor: ...

    def dot(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def equal(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def expand_dims(
        x: mdt.BackendTensor, axis: int | Sequence[int]
    ) -> mdt.BackendTensor: ...

    def floor_divide(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def getitem(x: mdt.BackendTensor, index: Any) -> mdt.BackendTensor: ...

    def greater(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def greater_equal(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def less(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def less_equal(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def logical_and(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def logical_or(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def logical_xor(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def matmul(x: mdt.BackendTensor, y: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def mod(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def multiply(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def not_equal(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def power(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def reshape(
        x: mdt.BackendTensor, shape: int | Sequence[int]
    ) -> mdt.BackendTensor: ...

    def subtract(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def tensordot(x: mdt.BackendTensor, y: mdt.BackendTensor) -> mdt.BackendTensor: ...

    def true_divide(
        x: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def unbroadcast(
        x: mdt.BackendTensor, shape: Sequence[int]
    ) -> mdt.BackendTensor: ...

    def clip(
        x: mdt.BackendTensor,
        a_min: int | float | mdt.BackendTensor | None,
        a_max: int | float | mdt.BackendTensor | None,
    ) -> mdt.BackendTensor: ...

    def swapaxes(x: mdt.BackendTensor, axis1: int, axis2: int) -> mdt.BackendTensor: ...

    def where(
        condition: int | float | mdt.BackendTensor,
        y: int | float | mdt.BackendTensor,
        z: int | float | mdt.BackendTensor,
    ) -> mdt.BackendTensor: ...

    def ones_like(
        a: int | float | mdt.BackendTensor, allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def ones(
        shape: int | Sequence[int], allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def zeros_like(
        a: int | float | mdt.BackendTensor, allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def zeros(
        shape: int | Sequence[int], allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def full_like(
        a: mdt.BackendTensor,
        x: int | float | mdt.BackendTensor,
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def full(
        shape: int | Sequence[int], allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def concatenate(
        arrays: Sequence[int | float | mdt.BackendTensor],
        axis: int | None = 0,
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def index_add(
        a: int | float | mdt.BackendTensor,
        indices: int | float | mdt.BackendTensor,
        b: int | float | mdt.BackendTensor | None = None,
    ): ...

    def isin(
        element: int | float | mdt.BackendTensor,
        test_elements: List[int | float | mdt.BackendTensor],
    ) -> mdt.BackendTensor: ...

    def unravel_index(
        indices: int | float | mdt.BackendTensor,
        shape: Sequence[int],
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def vmap(
        fun: Callable[[mdt.BackendTensor], mdt.BackendTensor],
    ) -> Callable[[mdt.BackendTensor], mdt.BackendTensor]: ...

    def take_along_axis(
        arr: mdt.BackendTensor,
        indices: mdt.BackendTensor,
        axis: int | None = None,
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def put_along_axis(
        arr: mdt.BackendTensor,
        indices: mdt.BackendTensor,
        values: int | float | mdt.BackendTensor,
        axis: int | None,
    ): ...

    def repeat(
        a: int | float | mdt.BackendTensor,
        repeats: int | Sequence[int],
        allow_grad: py_bool = False,
        axis: int | None = None,
    ) -> mdt.BackendTensor: ...

    def tile(
        A: int | float | mdt.BackendTensor,
        reps: int | float | mdt.BackendTensor,
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def arange(
        *args: int | float, allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def stack(
        arrays: Sequence[mdt.BackendTensor],
        axis: int | None = 0,
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def save(file, arr: int | float | mdt.BackendTensor): ...

    def load(file, allow_grad: py_bool = False) -> mdt.BackendTensor: ...

    def choice(
        a: int | float | mdt.BackendTensor,
        size: int | Sequence[int] | None = None,
        replace: py_bool = True,
        p: int | float | mdt.BackendTensor | None = None,
    ) -> mdt.BackendTensor: ...

    def rand(
        *dims: int | None, allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def randint(
        low: int | float | mdt.BackendTensor,
        high: int | float | mdt.BackendTensor | None = None,
        size: int | Sequence[int] | None = None,
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def randn(
        *dims: int | None, allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def binomial(
        n: int | mdt.BackendTensor[int],
        p: float | mdt.BackendTensor[float],
        size: Tuple[int] | None = None,
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def permutation(
        x: int | mdt.BackendTensor, allow_grad: py_bool = False
    ) -> mdt.BackendTensor: ...

    def shuffle(x: mdt.BackendTensor): ...

    def split(
        ary: mdt.BackendTensor,
        indices_or_sections: int | Sequence[int],
        axis: int = 0,
        allow_grad: py_bool = False,
    ) -> mdt.BackendTensor: ...

    def tensor_shape(data: mdt.BackendTensor) -> Tuple[int, ...]: ...

    def tensor_size(data: mdt.BackendTensor) -> int: ...

    def tensor_ndim(data: mdt.BackendTensor) -> int: ...

    def tensor_dtype(data: mdt.BackendTensor) -> mdt.dtype: ...

    def tensor_item(data: mdt.BackendTensor) -> Any: ...

    def repr(data: mdt.BackendTensor) -> str: ...

    def len(data: mdt.BackendTensor) -> int: ...

    def array_interface(data: mdt.BackendTensor) -> dict[str, Any]: ...

    def array(
        data: mdt.BackendTensor,
        dtype: mdt.dtype | None = None,
        copy: py_bool | None = None,
    ) -> mdt.BackendTensor: ...

    dtype: mdt.dtype

    float64: mdt.dtype

    float32: mdt.dtype

    float16: mdt.dtype

    uint64: mdt.dtype

    uint32: mdt.dtype

    uint16: mdt.dtype

    uint8: mdt.dtype

    int64: mdt.dtype

    int32: mdt.dtype

    int16: mdt.dtype

    int8: mdt.dtype

    bool: mdt.dtype

    nan: Any

    def as_numpy(a: mdt.BackendTensor) -> np.array: ...

    name: str
