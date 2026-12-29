from __future__ import annotations

from typing import TYPE_CHECKING

import minidiff as md
from minidiff.topology import OpNode
from minidiff.utils import try_unwrap

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any, ParamSpec

    P = ParamSpec("P")

    import minidiff.typing as mdt


# allow gradient tracking if at least one of the input tensors allows a gradient
def _should_allow_grad(op_inputs: Sequence[Any]):
    if not md.grad_allowed_():
        return False

    for x in op_inputs:
        if isinstance(x, md.Tensor) and x.allow_grad:
            return True

    return False


def _validate_op_inputs(op_inputs: Sequence[Any], tensor_only: bool):
    success = False
    for t in op_inputs:
        is_tensor = isinstance(t, md.Tensor)
        # if it's a tensor and we only require one tensor, then success and we can early return
        # if it's not a tensor and we require all tensors, then failure and we can early return
        success = is_tensor
        if (is_tensor and not tensor_only) or (not is_tensor and tensor_only):
            break

    if success:
        return

    if tensor_only:
        raise ValueError("This function only supports minidiff Tensors")
    else:
        raise ValueError("This function requires at least one minidiff Tensor argument")


class OpClass:
    def create_forward(self) -> mdt.GenericFunc:
        raise NotImplementedError

    def create_grads(self) -> Sequence[mdt.GenericOpGrad | None]:
        raise NotImplementedError


class UnaryOpClass(OpClass):
    def create_forward(self) -> mdt.UnaryFunc:
        raise NotImplementedError

    def create_grads(self) -> Sequence[mdt.UnaryOpGrad | None]:
        raise NotImplementedError


class BinaryOpClass(OpClass):
    def create_forward(self) -> mdt.BinaryFunc:
        raise NotImplementedError

    def create_grads(self) -> Sequence[mdt.BinaryOpGrad | None]:
        raise NotImplementedError


class TernaryOpClass(OpClass):
    def create_forward(self) -> mdt.TernaryFunc:
        raise NotImplementedError

    def create_grads(self) -> Sequence[mdt.TernaryOpGrad | None]:
        raise NotImplementedError


# decorators which just convert a generic function to an op
def op_func(
    **kwargs,
) -> Callable[[Callable[P, md.Tensor]], Callable[P, md.Tensor]]:
    def wrapper(func: Callable[P, md.Tensor]) -> Callable[P, md.Tensor]:
        return create_op_func(forward_func=func, **kwargs)

    return wrapper


def unary_op_func(
    **kwargs,
) -> Callable[[Callable[P, md.Tensor]], Callable[P, md.Tensor]]:
    def wrapper(func: Callable[P, md.Tensor]) -> Callable[P, md.Tensor]:
        return create_unary_op_func(forward_func=func, **kwargs)

    return wrapper


def binary_op_func(
    **kwargs,
) -> Callable[[Callable[P, md.Tensor]], Callable[P, md.Tensor]]:
    def wrapper(func: Callable[P, md.Tensor]) -> Callable[P, md.Tensor]:
        return create_binary_op_func(forward_func=func, **kwargs)

    return wrapper


def ternary_op_func(
    **kwargs,
) -> Callable[[Callable[P, md.Tensor]], Callable[P, md.Tensor]]:
    def wrapper(func: Callable[P, md.Tensor]) -> Callable[P, md.Tensor]:
        return create_ternary_op_func(forward_func=func, **kwargs)

    return wrapper


# the generator functions expect Tensor functions, this just turns numpy-like to Tensor
def as_minidiff(func: Callable[..., Any]) -> Callable[..., md.Tensor]:
    def wrapper(*args, **kwargs):
        allow_grad = _should_allow_grad(args)

        wrapped_args = try_unwrap(args)
        wrapped_kwargs = try_unwrap(kwargs)

        output = func()(*wrapped_args, **wrapped_kwargs)
        as_tensor = md.Tensor(output, allow_grad=allow_grad)

        return as_tensor

    f = func()
    wrapper.__name__ = f.__name__
    wrapper.__qualname__ = f.__qualname__ if hasattr(f, "__qualname__") else f.__name__

    return wrapper


def create_op_func(
    forward_func: Callable[P, md.Tensor],
    grad_funcs: Sequence[mdt.GenericOpGrad | None],
    propagate_kwargs: bool = False,
    is_differentiable: bool = True,
    tensor_only: bool = False,
    op_name: str | None = None,
) -> Callable[P, md.Tensor]:
    # if the function is not differentiable, we still want to propagate the gradient to avoid breaking the
    # graph, but it is smarter to just zero out the gradients.
    if not is_differentiable:
        grad_funcs = [None for _ in range(len(grad_funcs))]

    if op_name is None:
        op_name = forward_func.__name__

    def minidiff_func(*op_inputs: P.args, **op_kwargs: P.kwargs) -> md.Tensor:
        _validate_op_inputs(op_inputs, tensor_only)
        allow_grad = _should_allow_grad(op_inputs)
        output = forward_func(*op_inputs, **op_kwargs)
        output.allow_grad = allow_grad

        # only attach a node if we're allowed to track gradients right now, and the tensor wants to track its gradient
        if is_differentiable and allow_grad and md.grad_allowed_():
            output.op_node = OpNode(
                grad_functions=grad_funcs,
                op_inputs=op_inputs,
                op_kwargs=op_kwargs,
                op_name=op_name,
                propagate_kwargs=propagate_kwargs,
            )
            output.is_leaf = False

            # out_id, out_ref = id(output), weakref.ref(output)
            for t in output.op_node.tensor_inputs:
                t.op_node.child_nodes.append(output)
                # t.op_node.child_nodes[out_id] = out_ref

        return output

    minidiff_func.__name__ = op_name
    minidiff_func.__qualname__ = f"<op func '{op_name}'>"

    return minidiff_func


# single argument
def create_unary_op_func(
    forward_func: Callable[P, md.Tensor],
    grad: mdt.UnaryOpGrad | None = None,
    propagate_kwargs: bool = False,
    is_differentiable: bool = True,
    op_name: str | None = None,
) -> Callable[P, md.Tensor]:
    return create_op_func(
        forward_func=forward_func,
        grad_funcs=[grad],
        propagate_kwargs=propagate_kwargs,
        is_differentiable=is_differentiable,
        tensor_only=True,
        op_name=op_name,
    )


# two arguments
def create_binary_op_func(
    forward_func: Callable[P, md.Tensor],
    grad_x: mdt.BinaryOpGrad | None = None,
    grad_y: mdt.BinaryOpGrad | None = None,
    propagate_kwargs: bool = False,
    is_differentiable: bool = True,
    tensor_only: bool = False,
    op_name: str | None = None,
) -> Callable[P, md.Tensor]:
    return create_op_func(
        forward_func=forward_func,
        grad_funcs=[grad_x, grad_y],
        propagate_kwargs=propagate_kwargs,
        is_differentiable=is_differentiable,
        tensor_only=tensor_only,
        op_name=op_name,
    )


# three arguments
def create_ternary_op_func(
    forward_func: Callable[P, md.Tensor],
    grad_x: mdt.TernaryOpGrad | None = None,
    grad_y: mdt.TernaryOpGrad | None = None,
    grad_z: mdt.TernaryOpGrad | None = None,
    propagate_kwargs: bool = False,
    is_differentiable: bool = True,
    tensor_only: bool = False,
    op_name: str | None = None,
) -> Callable[P, md.Tensor]:
    return create_op_func(
        forward_func=forward_func,
        grad_funcs=[grad_x, grad_y, grad_z],
        propagate_kwargs=propagate_kwargs,
        is_differentiable=is_differentiable,
        tensor_only=tensor_only,
        op_name=op_name,
    )


__all__ = [
    "BinaryOpClass",
    "OpClass",
    "TernaryOpClass",
    "UnaryOpClass",
    "as_minidiff",
    "binary_op_func",
    "create_binary_op_func",
    "create_op_func",
    "create_ternary_op_func",
    "create_unary_op_func",
    "op_func",
    "ternary_op_func",
    "unary_op_func",
]
