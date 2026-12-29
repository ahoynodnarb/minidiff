from __future__ import annotations

from typing import TYPE_CHECKING

import minidiff as md

if TYPE_CHECKING:
    from typing import List, Literal, Set, Tuple


# this accumulates gradients for the input tensors through chain rule (reverse-mode)
def _update_grads(
    tensor: md.Tensor, in_place: bool = False, included_ids: Set[int] | None = None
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


def _unpruned_body(tensor: md.Tensor, *prune: md.Tensor) -> Set[md.Tensor]:
    included = set()
    stack = list(prune)
    while stack:
        top = stack.pop()
        if top is tensor:
            continue

        for parent in top.op_node.parent_nodes:
            if id(parent) in included:
                continue
            included.add(id(parent))
            stack.append(parent)

    return included


def _pruned_ids(tensor: md.Tensor, *prune: md.Tensor) -> Set[int]:
    included = set()
    stack = list(prune)
    while stack:
        top = stack.pop()
        included.add(id(top))
        if top is tensor:
            continue

        # for child_id, child in top.op_node.child_nodes.items():
        for child in top.op_node.child_nodes:
            child_id = id(child)
            if child_id in included:
                continue
            stack.append(child)
            # stack.append(child())

    return included


def _toposort(tensor: md.Tensor, included: Set[int] | None) -> List[md.Tensor]:
    stack = [tensor]
    postorder = []
    while stack:
        top = stack.pop()
        # if included is None or id(top) in included:
        postorder.append(top)

        for t in top.op_node.tensor_inputs:
            if included is None or id(t) in included:
                stack.append(t)
        # stack.extend(top.op_node.tensor_inputs)

    topo = list({id(x): x for x in reversed(postorder)}.values())
    # topo = []
    # seen = set()
    # for t in reversed(postorder):
    #     if id(t) in seen:
    #         continue
    #     seen.add(id(t))
    #     topo.append(t)

    return topo


def _toposort_orig(tensor: md.Tensor, *prune: md.Tensor) -> List[md.Tensor]:
    included = _unpruned_body(*prune) if prune else set()
    print(f"(orig) {included=}")

    stack = [tensor]
    postorder = []
    while stack:
        top = stack.pop()
        postorder.append(top)

        for t in top.op_node.tensor_inputs:
            if not prune or id(t) in included:
                stack.append(t)

    topo = []
    seen = set()
    for t in reversed(postorder):
        if id(t) in seen:
            continue
        seen.add(id(t))
        topo.append(t)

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
) -> Tuple[md.Tensor]:
    if cleanup_mode not in ["keep", "prune"]:
        raise ValueError(f"Cleanup mode not recognized ({cleanup_mode})")

    if not tensor.allow_grad:
        raise ValueError(
            f"Cannot accumulate gradients on a tensor with gradient tracking disabled"
        )

    included_ids = _pruned_ids(tensor, *wrt) if wrt else None
    traversal = _toposort(tensor, included_ids)

    # default to leaves
    if not wrt:
        wrt = tuple(t for t in traversal if t.is_leaf)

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
            # in the body but not a leaf
            if not t.is_leaf:
                _update_grads(t, in_place=in_place, included_ids=included_ids)

            if cleanup_mode == "prune":
                t.prune()  # will have to do this recursively if t is not a leaf

            if id(t) in wrt_ids:
                continue

            # clean up intermediate work
            if in_place and (not retain_grads and t.graph_refs == 0):
                t.grad = None

    grads = tuple(t.op_node.grad for t in wrt)

    for t in traversal:
        t.op_node.grad = None

    return grads


# # this does the actual advertised reverse-mode automatic differentiation.
# # I mostly just referenced this Wikipedia page: https://en.wikipedia.org/wiki/Automatic_differentiation
# def grad(
#     tensor: md.Tensor,
#     *wrt: md.Tensor,
#     retain_grads: bool = False,
#     cleanup_mode: Literal["keep", "prune"] = "keep",
#     allow_higher_order: bool = False,
#     reset_grads: bool = True,
#     in_place: bool = False,
# ) -> md.Tensor | None:
#     if cleanup_mode not in ["keep", "prune"]:
#         raise ValueError(f"Cleanup mode not recognized ({cleanup_mode})")

#     if not tensor.allow_grad:
#         raise ValueError(
#             f"Cannot accumulate gradients on a tensor with gradient tracking disabled"
#         )

#     ids = [id(t) for t in wrt]
#     included_ids = _pruned_ids(tensor, *wrt) if wrt else None
#     traversal = _toposort(tensor, included_ids)
#     print(f"first {[id(t) for t in traversal]}")
#     traversal_orig = _toposort_orig(tensor, *ids)
#     print(f"second {[id(t) for t in traversal_orig]}")

#     # assert all([id(x) == id(y) for x, y in zip(traversal, traversal_orig)])
#     # traversal = traversal_orig
#     # default to leaves

#     if not ids:
#         wrt = [t for t in traversal if t.is_leaf]
#         ids = [id(t) for t in wrt]

#     # some preprocessing
#     if reset_grads:
#         for t in traversal:
#             t.grad = None

#     with md.enable_grad(allow_higher_order):
#         seed = md.ones_like(tensor)
#         tensor.op_node.grad = seed
#         if in_place:
#             tensor.grad = seed

#         for t in reversed(traversal):
#             if not (t.is_leaf or id(t) in ids):
#                 _update_grads(t, in_place=in_place)

#             # clean up intermediate work
#             if id(t) not in ids:
#                 if cleanup_mode == "prune":
#                     t.prune()

#                 if not retain_grads and t.graph_refs == 0:
#                     t.grad = None

#     grads = [t.op_node.grad for t in wrt]

#     for t in wrt:
#         t.op_node.grad = None
#         if cleanup_mode == "prune":
#             t.prune()

#     for t in traversal:
#         assert t.op_node.grad is None

#     return grads


__all__ = ["grad"]
