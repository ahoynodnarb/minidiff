from __future__ import annotations

from typing import TYPE_CHECKING

import minidiff as md

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    import minidiff.typing as mdt


# OpNodes represent operations on the computation graph, with incoming edges being the input tensors, and outgoing the output tensors
class OpNode:
    def __init__(
        self,
        grad_functions: Sequence[mdt.GenericOpGrad | None],
        op_inputs: Sequence[Any],
        op_kwargs: dict[str, Any] | None = None,
        op_name: str | None = None,
        propagate_kwargs: bool = False,
    ):
        self.grad_functions = grad_functions

        self.op_inputs = op_inputs

        if op_kwargs is None:
            op_kwargs = {}
        self.op_kwargs = op_kwargs

        if op_name is None:
            op_name = ""
        self.op_name = op_name

        self.propagate_kwargs = propagate_kwargs

        self.tensor_inputs = [t for t in op_inputs if isinstance(t, md.Tensor)]

        for tensor in self.tensor_inputs:
            tensor.graph_refs += 1

        self.grad = None
        self.child_nodes = []
        # self.child_nodes = {}

    def __repr__(self) -> str:
        return f"{self.op_name}({', '.join([str(x) for x in self.op_inputs])})"


class LeafNode(OpNode):
    def __init__(self):
        super().__init__(grad_functions=[], op_inputs=[])
