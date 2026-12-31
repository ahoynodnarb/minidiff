from __future__ import annotations

from typing import TYPE_CHECKING

import minidiff as md

if TYPE_CHECKING:
    from typing import Literal


# this accumulates gradients for the input tensors through chain rule (reverse-mode)
def _update_grads(
    tensor: md.Tensor, in_place: bool = False, included_ids: set[int] | None = None
):
    # don't use no_grad() here because we are assuming gradients already don't track their gradients,
    # and if they do, they may be doing higher-order partial derivatives
    if tensor.is_leaf:
        return

    node = tensor.op_node
    kwargs = node.op_kwargs if node.propagate_kwargs else {}

    for op_input, grad_function in zip(node.op_inputs, node.grad_functions):
        if not isinstance(op_input, md.Tensor):
            continue
        if not op_input.allow_grad:
            continue
        if grad_function is None:
            continue
        if not (included_ids is None or id(op_input) in included_ids):
            continue

        grad_computation = grad_function(*node.op_inputs, node.grad, **kwargs)
        # if broadcasting occured during the forward pass, we need to collect gradients
        # back in the backward pass so that the gradients are correctly distributed
        if grad_computation.shape == op_input.shape:
            collected_grad = grad_computation
        else:
            collected_grad = md.unbroadcast(grad_computation, op_input.shape)

        child_node = op_input.op_node
        if child_node.grad is None:
            child_node.grad = collected_grad
        else:
            child_node.grad = child_node.grad + collected_grad

        if in_place:
            op_input.grad = child_node.grad


# remember to remove from children when pruning


def _process_graph(
    tensor: md.Tensor, *prune: md.Tensor
) -> tuple[tuple[md.Tensor, ...], set[int]]:
    included = set()
    highest_ids = {id(t) for t in prune}
    stack = list(prune)
    while stack:
        top = stack.pop()
        included.add(id(top))
        if top is tensor:
            continue

        for child_id, child_ref in top.op_node.child_nodes.items():
            # if a child tensor is in prune, then obviously it can't be at the highest level depth
            highest_ids.discard(child_id)
            if child_id in included:
                continue
            stack.append(child_ref())

    prune_highest = tuple(t for t in prune if id(t) in highest_ids)

    return prune_highest, included


# keep track of whether the tensor's subgraph has already been expanded.
# if expanded and we've seen it, then don't add to the toposort


def _toposort(tensor: md.Tensor, included_ids: set[int] | None) -> list[md.Tensor]:
    stack = [(tensor, False)]
    seen = set()
    topo = []
    while stack:
        top, expanded = stack.pop()
        # expanded means back on the way up
        if expanded:
            if id(top) not in seen:
                topo.append(top)
                seen.add(id(top))

            continue

        # otherwise means we're on the way down

        stack.append((top, True))

        # leaf tensors are always expanded since they have no parents
        for t in top.op_node.tensor_inputs:
            if id(t) not in seen and (included_ids is None or id(t) in included_ids):
                stack.append((t, t.is_leaf))

    return topo


# this does the actual advertised reverse-mode automatic differentiation.
# I mostly just referenced this Wikipedia page: https://en.wikipedia.org/wiki/Automatic_differentiation
def grad(
    tensor: md.Tensor,
    *wrt: md.Tensor,
    retain_grads: bool = False,
    cleanup_mode: Literal["keep", "prune"] = "keep",
    allow_higher_order: bool = False,
    reset_grads: bool = False,
    in_place: bool = False,
) -> tuple[md.Tensor]:
    if cleanup_mode not in ["keep", "prune"]:
        raise ValueError(f"Cleanup mode not recognized ({cleanup_mode})")

    if not tensor.allow_grad:
        raise ValueError(
            "Cannot accumulate gradients on a tensor with gradient tracking disabled"
        )

    prune_highest, included_ids = _process_graph(tensor, *wrt) if wrt else (None, None)
    traversal = _toposort(tensor, included_ids)
    # default to leaves
    if not wrt:
        wrt = tuple(t for t in traversal if t.is_leaf)
        prune_highest, included_ids = wrt, None

    prune_highest_ids = tuple(id(t) for t in prune_highest)
    wrt_ids = tuple(id(t) for t in wrt)

    # some preprocessing
    if reset_grads:
        for t in traversal:
            t.grad = None

    with md.enable_grad(allow_higher_order):
        seed = md.ones_like(tensor)
        tensor.op_node.grad = seed
        if in_place:
            tensor.grad = seed

        for t in reversed(traversal):
            if not (id(t) in prune_highest_ids or t.is_leaf):
                _update_grads(t, in_place=in_place, included_ids=included_ids)

                # will have to do this recursively if t is in prune_highest
                if cleanup_mode == "prune":
                    t.prune(recursively=False)

            # clean up intermediate work
            if (
                id(t) not in wrt_ids
                and in_place
                and not (retain_grads or len(t.op_node.child_nodes) > 0)
            ):
                t.grad = None

    grads = tuple(t.op_node.grad for t in wrt)

    for t in traversal:
        t.op_node.grad = None

    if cleanup_mode == "prune":
        for t in prune_highest:
            t.prune(recursively=True)

    return grads


# identify the highest tensors of interest
# prune everything down to the highest tensors
# recursively prune from highest tensors up to the leaves

__all__ = ["grad"]
