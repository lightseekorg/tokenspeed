"""Tensor selection by name and byte range."""

from fnmatch import fnmatchcase
import random

import pytest
import torch

from futuretensor._runtime.loading import compile_name_matcher

from support import byte_tensors
from support import write_safetensors


def test_any_pattern_list_selects_what_fnmatch_selects():
    draw = random.Random(52)
    symbols = r"xy90.*?[]!^-\(){}|+$"

    def text(shortest):
        return "".join(draw.choice(symbols) for _ in range(draw.randint(shortest, 11)))

    for _ in range(50):
        patterns = ["plain.name", "name]", r"name\9"] + [text(1) for _ in range(6)]
        matches = compile_name_matcher(patterns)
        for name in patterns + [text(0) for _ in range(30)]:
            assert matches(name) is any(fnmatchcase(name, pattern) for pattern in patterns), (patterns, name)


@pytest.mark.parametrize("tensor_filter",
                         ["weight", [7], [None],
                          ("weight",), frozenset({"weight"}), str.isalpha],
                         ids=["str", "int", "None", "tuple", "set", "callable"])
def test_filter_must_be_a_list_of_str(tensor_filter):
    with pytest.raises(TypeError, match="tensor_filter must be a list of str"):
        compile_name_matcher(tensor_filter)


# Each size is a different power of two, so the selected bytes tell which tensors were selected.
SIZES = {"bias[1]": 1, "bias1": 2, "head.bias1": 4, "Bias1": 8, "bias2": 16}


@pytest.mark.parametrize("tensor_filter, selected", [
    (["bias[1]"], ["bias1"]),
    (["bias*"], ["bias[1]", "bias1", "bias2"]),
    (["*1", "bias2"], ["bias1", "head.bias1", "Bias1", "bias2"]),
    (None, list(SIZES)),
    ([], []),
])
def test_loader_knows_every_tensor_and_counts_the_selected(machine, tmp_path, tensor_filter, selected):
    entries = byte_tensors(SIZES)
    path = write_safetensors(tmp_path / "named.safetensors", dict(reversed(entries.items())), bytes(31))
    loader = machine.prepare(path, tensor_filter=tensor_filter)
    assert loader.keys() == list(SIZES)
    assert [loader.get_tensor_metadata(name) for name in SIZES] == [(torch.uint8, (size,)) for size in SIZES.values()]
    assert loader.selected_tensor_size == sum(SIZES[name] for name in selected)


def test_selected_size_counts_only_the_requested_rows_of_a_part(machine, save):
    table = torch.zeros((5, 3), dtype=torch.int16)
    loader = machine.prepare(save({"table": table}), row_ranges={"table": (1, 3)})
    assert loader.selected_tensor_size == table[1:3].nbytes
    assert loader.checkpoint_shapes() == {"table": (5, 3)}


@pytest.mark.skipif(not hasattr(torch, "float4_e2m1fn_x2"), reason="requires packed F4 support")
def test_checkpoint_shapes_include_unselected_logical_f4_values(machine, tmp_path):
    header = {"packed": {"dtype": "F4", "shape": [2, 6], "data_offsets": [0, 6]}}
    path = write_safetensors(tmp_path / "packed.safetensors", header, bytes(6))
    loader = machine.prepare(path, tensor_filter=[])
    assert loader.checkpoint_shapes() == {"packed": (2, 6)}
    assert loader.get_tensor_metadata("packed")[1] == (2, 3)
