from __future__ import annotations

from collections import defaultdict, deque
from typing import TYPE_CHECKING

import minidiff as md

if TYPE_CHECKING:
    from typing import Literal


# this accumulates gradients for the input tensors through chain rule (reverse-mode)
def _update_grads(tensor: md.Tensor):
    # don't use no_grad() here because we are assuming gradients already don't track their gradients,
    # and if they do, they may be doing higher-order partial derivatives
    node = tensor.op_node
    if node is None:
        return

    for op_input, grad_function in zip(node.op_inputs, node.grad_functions):
        if not isinstance(op_input, md.Tensor):
            continue
        if not op_input.allow_grad:
            continue
        if grad_function is None:
            continue

        kwargs = node.op_kwargs if node.propagate_kwargs else {}
        grad_computation = grad_function(*node.op_inputs, tensor.grad, **kwargs)
        # if broadcasting occured during the forward pass, we need to collect gradients
        # back in the backward pass so that the gradients are correctly distributed
        if grad_computation.shape == op_input.shape:
            collected_grad = grad_computation
        else:
            collected_grad = md.unbroadcast(grad_computation, op_input.shape)

        if op_input.grad is None:
            op_input.grad = collected_grad
        else:
            op_input.grad = op_input.grad + collected_grad


def _get_count_map(tensor: md.Tensor):
    counts = defaultdict(int)
    stack = [tensor]
    while stack:
        top = stack.pop()
        top_id = id(top)
        node = top.op_node
        # if leaf or count is already non-zero then just skip child inputs
        if counts[top_id] == 0 and node is not None:
            stack.extend(node.tensor_inputs)

        counts[top_id] += 1

    return counts


# this does the actual advertised reverse-mode automatic differentiation.
# I mostly just referenced this Wikipedia page: https://en.wikipedia.org/wiki/Automatic_differentiation
def accumulate(
    tensor: md.Tensor,
    retain_grads: bool = False,
    cleanup_mode: Literal["keep", "prune"] = "prune",
    allow_higher_order: bool = False,
):
    if cleanup_mode not in ["keep", "prune"]:
        raise ValueError(f"Cleanup mode not recognized ({cleanup_mode})")

    if not tensor.allow_grad:
        raise ValueError(
            f"Cannot accumulate gradients on a tensor with gradient tracking disabled"
        )

    # computing higher order derivatives means partially re-traversing the subgraph for whichever variable
    # we're computing the higher order derivative of, so the graph needs to remain.
    # in accumulating gradients when calling backward() the second time, gradients from intermediates
    # will almost always be necessary so those have to be kept in memory too
    if allow_higher_order:
        retain_grads = True
        cleanup_mode = "prune"

    queue = deque([tensor])
    counts = _get_count_map(tensor)
    refs_left = counts.copy()
    seen = set()

    with md.enable_grad(allow_higher_order):
        tensor.grad = md.ones_like(tensor)

        while queue:
            top = queue.popleft()
            top_id = id(top)
            node = top.op_node

            refs_left[top_id] -= 1
            seen.add(top_id)

            if node is not None and refs_left[top_id] == 0:
                # ensure we properly reset tensors every backward pass
                for t in node.tensor_inputs:
                    if refs_left[id(t)] == counts[id(t)]:
                        t.grad = None

                _update_grads(top)
                queue.extend(node.tensor_inputs)

                if not retain_grads:
                    top.grad = None

            if cleanup_mode == "prune":
                top.prune()
