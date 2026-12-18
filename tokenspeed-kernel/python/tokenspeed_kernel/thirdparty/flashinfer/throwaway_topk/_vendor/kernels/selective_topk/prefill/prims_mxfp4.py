# Copyright (c) 2026 by FlashInfer team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for TokenSpeed Kimi prefill. See the adjacent NOTICE.

"""PrimsTS scheduling for the two MXFP4 filter layouts."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass.experimental.task_scheduling.resources import MemoryResource, consumer_work
from cutlass.experimental.task_scheduling.schedule_builder import domain_loop, schedule
from cutlass.experimental.task_scheduling.task import Task
from cutlass.experimental.task_scheduling.task_manager import TaskManager


@dataclass(kw_only=True)
class TileStream(MemoryResource):
    # Each work item owns a full persistent stream. The native block-scale
    # pipelines below order individual KV and accumulator stages within it.
    body: cutlass.Constexpr

    @consumer_work
    @cute.jit
    def process_tiles(self, stage_info):
        self.body()


@schedule
def stream_schedule(stream):
    with domain_loop(1):
        stream.process_tiles()


def schedule_stream(name, start, count, registers, body):
    stream = TileStream(name=name + "Tiles", body=body)
    return Task(
        src_resources=[stream],
        dst_resources=[],
        warp_idx=start,
        num_warps=count,
        schedule=stream_schedule(stream),
        num_registers=registers,
        name=name,
    )


def run_filter_tasks(
    math,
    math_registers,
    store_registers,
    load_tiles,
    load_odd,
    mma_first,
    mma_second,
    reduce_publish,
):
    def idle():
        pass

    tasks = [
        schedule_stream("LoadMX", math, 1, store_registers, load_tiles),
        schedule_stream(
            "Padding" if load_odd is None else "LoadOdd",
            math + 1,
            1,
            store_registers,
            idle if load_odd is None else load_odd,
        ),
        schedule_stream("MmaMX0", math + 2, 1, store_registers, mma_first),
        schedule_stream("MmaMX1", math + 3, 1, store_registers, mma_second),
        schedule_stream("PublishBF16", 0, math, math_registers, reduce_publish),
    ]
    manager = TaskManager(
        tasks=tasks,
        resource_dependency_graph={task.src_resources[0]: [] for task in tasks},
        verbose=False,
    )
    manager.setup_resources_and_tasks()
    manager.run()
