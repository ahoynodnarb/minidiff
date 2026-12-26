from __future__ import annotations

from typing import TYPE_CHECKING

import minidiff as md

if TYPE_CHECKING:
    from typing import Any, Dict, Optional, Sequence

    import minidiff.typing as mdt


# OpNodes represent operations on the computation graph, with incoming edges being the input tensors, and outgoing the output tensors
class OpNode:
    def __init__(
        self,
        grad_functions: Sequence[Optional[mdt.GenericOpGrad]],
        op_inputs: Sequence[Any],
        op_kwargs: Optional[Dict[str, Any]] = None,
        op_name: Optional[str] = None,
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

        self.tensor_inputs = [x for x in op_inputs if isinstance(x, md.Tensor)]

        for tensor in self.tensor_inputs:
            tensor.graph_refs += 1

    def __repr__(self) -> str:
        return f"{self.op_name}({', '.join([str(x) for x in self.op_inputs])})"
