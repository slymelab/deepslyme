# Copyright 2026 The SlymeLab Team
# SPDX-License-Identifier: MIT

from collections.abc import Mapping
from typing import Any

import ray
from slyme.context import Context, RefLike
from slyme.node import Auto, Node, node


@ray.remote
class SlymeRayActor:
    def __init__(
        self,
        ctx: Context,
        init_node: Node | None,
        exec_node: Node,
    ):
        self.ctx = ctx

        if init_node is not None:
            init_node(self.ctx)

        self.exec_node = exec_node

    def exec(
        self,
        inputs: Mapping[RefLike, Any],
        output_refs: list[RefLike],
    ) -> Any:
        self.ctx.update(inputs)
        self.exec_node(self.ctx)
        return self.ctx.extract(output_refs)


@node
def ray_node(
    ctx: Context,
    /,
    *,
    actor_handle: Any,
    inputs: Auto[dict],
    outputs: Mapping[RefLike, RefLike],
    resolve_outputs: bool = False,
) -> None:
    num_outs = len(outputs)

    if num_outs == 0:
        actor_handle.exec.remote(inputs, [])
        return

    output_refs_list = list(outputs.values())
    result_refs = actor_handle.exec.options(num_returns=num_outs).remote(
        inputs, output_refs_list
    )

    if num_outs == 1:
        result_refs = [result_refs]
    else:
        result_refs = list(result_refs)

    if resolve_outputs:
        result_values = ray.get(result_refs)
    else:
        result_values = result_refs

    update_dict: dict[RefLike, Any] = {
        local_key: val for local_key, val in zip(outputs.keys(), result_values)
    }
    ctx.update(update_dict)
